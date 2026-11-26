// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: FSR 4.1.1 replay on Vulkan (fsr411.h). The frame is the DLL's 29 dispatches: SPD auto
// exposure, prepass, pass0_post, model passes 1..12 each followed by its _post pass (tensor border
// clears), postpass, RCAS. The rules for group counts, the tensor size table and the constants
// are the ones tools/fsr4cap/extract.py checks against the recorded D3D12 frames. The DLL's FP8
// matrix variant (RDNA4) has the same passes, constants and buffers, other shaders and weights,
// and other group counts (Rules).

#include "fsr411.h"
#include "shim/bb_env.h"

#include <bit>
#include <initializer_list>
#include <vector>
#include <string_view>
#include <map>
#include <fstream>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <array>
#include <algorithm>

namespace Fsr411 {

namespace {

/// What a pass does, for its group counts: SPD auto exposure, prepass, a tensor border clear
/// (the _post passes), a model pass, postpass, RCAS.
enum class Kind : uint8_t { Spd, Prepass, Border, Model, Postpass, Rcas };
struct PassDesc {
    const char* name; ///< its asset file (<name>.spv)
    Kind kind;
    uint8_t level;    ///< Border/Model: the tensor level (1/2^level of the aligned output)
    uint32_t tile[2]; ///< Model: tensor elements per group; Prepass/Postpass: output pixels
};
/// The most passes of a model (FSR 4.1.1's 29 dispatches).
constexpr uint32_t kPassCount = 29;

/// A model as the DLL dispatches it (extract.py VARIANTS and LITE): its passes, the alignment of
/// the tensors' width whose border the _post passes clear (up to align + 1 columns right of it),
/// the tensor size table (CsTensorSizes: shifts of the aligned output), the scratch buffer per
/// tier and the weights' size.
struct Rules {
    const char* name;
    const char* folder; ///< of its asset sets
    std::array<PassDesc, kPassCount> passes;
    uint32_t pass_count;
    uint32_t post_align;
    std::array<uint8_t, 17> tensor_shift;
    uint32_t scratch[2]; ///< bytes: t1080, t2160
    uint32_t initializer_size;
};

/// A tensor size table entry the model does not have (left 0).
constexpr uint8_t kNoTensor = 0xff;

/// FSR 4.1.1's model (the DLL's 29 dispatches): SPD, prepass, pass0_post, model passes 1..12 each
/// followed by its _post pass, postpass, RCAS; `tile` per model pass.
constexpr Rules FullModel(const char* name, const char* folder, const uint32_t (&tile)[13][2],
                          const uint32_t (&prepass)[2], const uint32_t (&postpass)[2],
                          uint32_t post_align) {
    constexpr const char* kModel[13] = {"",      "pass1", "pass2", "pass3",  "pass4",  "pass5", "pass6",
                                        "pass7", "pass8", "pass9", "pass10", "pass11", "pass12"};
    constexpr const char* kPost[13] = {"pass0_post", "pass1_post",  "pass2_post",  "pass3_post", "pass4_post",
                                       "pass5_post", "pass6_post",  "pass7_post",  "pass8_post", "pass9_post",
                                       "pass10_post", "pass11_post", "pass12_post"};
    constexpr uint8_t kRunLevel[13] = {1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 2, 2, 1};
    constexpr uint8_t kPostLevel[13] = {1, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 1, 1};
    Rules r{name, folder, {}, 0, post_align, {1, 0, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 1, 1, 0, 0, 0},
            {20880256u, 83232256u}, 131072};
    r.passes[r.pass_count++] = {"spd", Kind::Spd, 0, {}};
    r.passes[r.pass_count++] = {"prepass", Kind::Prepass, 0, {prepass[0], prepass[1]}};
    r.passes[r.pass_count++] = {kPost[0], Kind::Border, kPostLevel[0], {}};
    for (uint32_t k = 1; k <= 12; ++k) {
        r.passes[r.pass_count++] = {kModel[k], Kind::Model, kRunLevel[k], {tile[k][0], tile[k][1]}};
        r.passes[r.pass_count++] = {kPost[k], Kind::Border, kPostLevel[k], {}};
    }
    r.passes[r.pass_count++] = {"postpass", Kind::Postpass, 0, {postpass[0], postpass[1]}};
    r.passes[r.pass_count++] = {"rcas", Kind::Rcas, 0, {}};
    return r;
}

constexpr uint32_t kInt8Tiles[13][2] = {{0, 0},  {64, 1}, {64, 1}, {64, 1}, {64, 1}, {64, 1}, {64, 1},
                                        {64, 1}, {64, 1}, {64, 1}, {64, 1}, {64, 1}, {64, 1}};
constexpr Rules kInt8 = FullModel("INT8", "", kInt8Tiles, {16, 16}, {32, 32}, 4);
constexpr uint32_t kFp8Tiles[13][2] = {{0, 0},  {16, 8}, {16, 8}, {32, 1}, {16, 4}, {16, 4}, {32, 1},
                                       {16, 2}, {16, 2}, {16, 1}, {16, 4}, {16, 1}, {16, 8}};
constexpr Rules kFp8 = FullModel("FP8", "fp8/", kFp8Tiles, {64, 2}, {64, 2}, 32);
/// The FP8 passes with FP8 emulated through FP16 matrices, as vkd3d-proton runs them on RDNA3.
constexpr Rules kFp8Emulated = [] {
    Rules r = kFp8;
    r.name = "FP8 (emulated)";
    r.folder = "fp8emu/";
    return r;
}();
/// FSR 4.1.2's INT8 model for RDNA2 (AMD's driver DLL, ffxProvider_FSR4_Int8_Navi2): the INT8
/// passes and weights, its own shaders, pass11 in 8x4 tiles.
constexpr uint32_t kNavi2Tiles[13][2] = {{0, 0},  {64, 1}, {64, 1}, {64, 1}, {64, 1}, {64, 1}, {64, 1},
                                         {64, 1}, {64, 1}, {64, 1}, {64, 1}, {8, 4},  {64, 1}};
constexpr Rules kNavi2 = FullModel("INT8 (RDNA2)", "navi2/", kNavi2Tiles, {16, 16}, {32, 32}, 4);
constexpr Rules MakeRules(const char* label, const char* subdir, std::array<uint8_t, 9> active_shifts,
                        uint32_t align, uint32_t scratch_1080, uint32_t scratch_2160,
                        uint32_t init_sz, std::initializer_list<PassDesc> list) {
    Rules out{};
    out.name = label;
    out.folder = subdir;
    out.tensor_shift.fill(kNoTensor);
    for (size_t i = 0; i < active_shifts.size(); ++i) {
        out.tensor_shift[i] = active_shifts[i];
    }
    out.post_align = align;
    out.scratch[0] = scratch_1080;
    out.scratch[1] = scratch_2160;
    out.initializer_size = init_sz;
    for (const PassDesc& item : list) {
        out.passes[out.pass_count++] = item;
    }
    return out;
}

constexpr PassDesc SpdStage() { return {"spd", Kind::Spd, 0, {}}; }
constexpr PassDesc PreStage(uint32_t tx, uint32_t ty) {
    return {"prepass", Kind::Prepass, 0, {tx, ty}};
}
constexpr PassDesc BorderStage(const char* tag, uint8_t lvl) {
    return {tag, Kind::Border, lvl, {}};
}
constexpr PassDesc ModelStage(const char* tag, uint8_t lvl, uint32_t tx, uint32_t ty) {
    return {tag, Kind::Model, lvl, {tx, ty}};
}
constexpr PassDesc PostStage(uint32_t tx, uint32_t ty) {
    return {"postpass", Kind::Postpass, 0, {tx, ty}};
}
constexpr PassDesc RcasStage() { return {"rcas", Kind::Rcas, 0, {}}; }

/// FSR 4.1.2's small INT8 model (ffxProvider_FSR4Lite_Int8; AMD's driver gives it to the Steam
/// Deck's and RDNA 3.5 APUs): 12 dispatches, three model passes at 1/2 and 1/4 of the output,
/// its own weights (27392 bytes). pass1 has two border clears (pass1_postb: the
/// second, at 1/4). Nine tensors in the size table.
constexpr Rules kLite = MakeRules(
    "INT8 Lite", "lite/", {1, 0, 1, 2, 2, 1, 0, 0, 0}, 4, 25027392u, 99820992u, 27392,
    {
        SpdStage(),
        PreStage(16, 16),
        BorderStage("pass0_post", 1),
        ModelStage("pass1", 1, 32, 4),
        BorderStage("pass1_post", 1),
        BorderStage("pass1_postb", 2),
        ModelStage("pass2", 2, 64, 1),
        BorderStage("pass2_post", 2),
        ModelStage("pass3", 2, 64, 1),
        BorderStage("pass3_post", 1),
        PostStage(32, 32),
        RcasStage(),
    });

constexpr std::array<uint8_t, 9> kCybomanShifts{1, 0, 1, 1, 2, 2, 2, 3, 3};

/// FSR 4.1.2 Lite Exact (Faster FSR 4 by cyboman): 12 dispatches (pass2 before pass1_postb),
/// 25 MB / 100 MB scratch, 131072-byte initializer buffer, tensor shifts 1..3.
constexpr Rules kLiteExact = MakeRules(
    "INT8 Lite Exact (cyboman)", "lite_exact/", kCybomanShifts, 4, 25027392u, 99820992u, 131072,
    {
        SpdStage(),
        PreStage(16, 16),
        BorderStage("pass0_post", 1),
        ModelStage("pass1", 1, 32, 4),
        BorderStage("pass1_post", 1),
        ModelStage("pass2", 2, 64, 1),
        BorderStage("pass1_postb", 1),
        BorderStage("pass2_post", 2),
        ModelStage("pass3", 2, 64, 1),
        BorderStage("pass3_post", 1),
        PostStage(32, 32),
        RcasStage(),
    });
/// FSR 4.1.2 Lite Lossy (Faster FSR 4 by cyboman): 9 dispatches per frame (pass0_post, pass1_postb,
/// pass3_post removed; alternating-frame reprojection handled in-shader with expanded scratch),
/// 131072-byte initializer buffer.
constexpr Rules kLiteLossy = MakeRules(
    "INT8 Lite Lossy (cyboman)", "lite_lossy/", kCybomanShifts, 4, 33369856u, 133094656u, 131072,
    {
        SpdStage(),
        PreStage(16, 16),
        ModelStage("pass1", 1, 32, 4),
        BorderStage("pass1_post", 1),
        ModelStage("pass2", 2, 64, 1),
        BorderStage("pass2_post", 2),
        ModelStage("pass3", 2, 64, 1),
        PostStage(32, 32),
        RcasStage(),
    });

uint32_t CeilDiv(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

/// The thread count of a border clear (_post pass), as its shader counts it: `kx` cells right of
/// the tensor in each of its rows, one halo row above and below, and the same for `ky` rows. It is
/// zero only when the tensor is empty (no cell of the tier's allocation to clear).
uint32_t BorderThreads(uint32_t w, uint32_t h, uint32_t tier_w, uint32_t tier_h, uint32_t align) {
    if (!w || !h) {
        return 0;
    }
    const uint32_t tw = (tier_w + align - 1) / align * align;
    const uint32_t kx = w <= tw ? std::min(tw + 1 - w, align + 1) : align + 1;
    const uint32_t ky = h <= tier_h ? std::min(tier_h + 1 - h, 1u) : 1u;
    const uint32_t row = w + 1 + kx;
    return row + h + h * kx + row * ky;
}

uint16_t FloatToHalf(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint16_t sign_bit = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t unbiased = static_cast<int32_t>((bits >> 23) & 0xffu) - 127;
    if (unbiased < -14) {
        return sign_bit;
    }
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign_bit | 0x7c00u);
    }
    const uint32_t mantissa = bits & 0x7fffffu;
    const uint32_t biased_half = static_cast<uint32_t>(unbiased + 15);
    uint32_t encoded = static_cast<uint32_t>(sign_bit) | (biased_half << 10) | (mantissa >> 13);
    const uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (encoded & 1u) != 0)) {
        encoded += 1u;
    }
    return static_cast<uint16_t>(encoded);
}

bool ReadFile(const std::string& path, std::vector<uint8_t>& data) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }
    data.resize(size_t(file.tellg()));
    file.seekg(0);
    return bool(file.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size())));
}

// ---- SPIR-V reflection ------------------------------------------------------------------------

struct Binding {
    uint32_t binding;
    VkDescriptorType type;
    std::string name;
};

struct Reflection {
    std::string entry = "main";
    uint32_t local_size[3] = {1, 1, 1};
    std::vector<Binding> bindings;
    bool matrices = false; ///< CooperativeMatrixKHR: runs as wave32
};

bool Reflect(const std::vector<uint32_t>& words, Reflection& out, std::string& error) {
    if (words.size() < 5 || words[0] != 0x07230203u) {
        error = "not SPIR-V";
        return false;
    }
    std::map<uint32_t, std::string> names;
    std::map<uint32_t, uint32_t> binding_of;
    struct Type {
        uint32_t op = 0;
        uint32_t a = 0, b = 0, c = 0; // image: sampled type, dim, sampled; pointer: class, pointee
    };
    std::map<uint32_t, Type> types;
    struct Var {
        uint32_t id, type, storage;
    };
    std::vector<Var> vars;
    const auto string_at = [&](size_t start, size_t end) {
        std::string s;
        for (size_t i = start; i < end; ++i) {
            for (int k = 0; k < 4; ++k) {
                const char ch = char((words[i] >> (8 * k)) & 0xffu);
                if (!ch) {
                    return s;
                }
                s.push_back(ch);
            }
        }
        return s;
    };
    for (size_t i = 5; i < words.size();) {
        const uint32_t count = words[i] >> 16, op = words[i] & 0xffffu;
        if (count == 0 || i + count > words.size()) {
            error = "malformed SPIR-V";
            return false;
        }
        const uint32_t* w = &words[i];
        switch (op) {
        case 17: // OpCapability
            out.matrices |= w[1] == 6022; // CooperativeMatrixKHR
            break;
        case 5: // OpName
            names[w[1]] = string_at(i + 2, i + count);
            break;
        case 15: // OpEntryPoint: model, id, name
            out.entry = string_at(i + 3, i + count);
            break;
        case 16: // OpExecutionMode LocalSize
            if (count >= 6 && w[2] == 17) {
                out.local_size[0] = w[3];
                out.local_size[1] = w[4];
                out.local_size[2] = w[5];
            }
            break;
        case 25: // OpTypeImage: result, sampled type, dim, depth, arrayed, ms, sampled, format
            types[w[1]] = {op, w[2], w[3], w[7]};
            break;
        case 26: // OpTypeSampler
            types[w[1]] = {op};
            break;
        case 30: // OpTypeStruct
            types[w[1]] = {op};
            break;
        case 32: // OpTypePointer: result, storage class, type
            types[w[1]] = {op, w[2], w[3]};
            break;
        case 59: // OpVariable: result type, result, storage class
            vars.push_back({w[2], w[1], w[3]});
            break;
        case 71: // OpDecorate
            if (count >= 4 && w[2] == 33) {
                binding_of[w[1]] = w[3];
            }
            break;
        default:
            break;
        }
        i += count;
    }
    for (const Var& v : vars) {
        const auto b = binding_of.find(v.id);
        if (b == binding_of.end()) {
            continue;
        }
        const Type& ptr = types[v.type];
        const Type& pointee = types[ptr.b];
        VkDescriptorType type;
        if (v.storage == 2) {
            type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        } else if (v.storage == 12) {
            type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        } else if (pointee.op == 26) {
            type = VK_DESCRIPTOR_TYPE_SAMPLER;
        } else if (pointee.op == 25) {
            const bool buffer = pointee.b == 5;
            if (pointee.c == 2) {
                type = buffer ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            } else {
                type = buffer ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            }
        } else {
            continue;
        }
        // dxil-spirv may declare one resource twice (typed views of a buffer): one binding.
        const bool seen = std::any_of(out.bindings.begin(), out.bindings.end(),
                                      [&](const Binding& x) { return x.binding == b->second; });
        if (!seen) {
            std::string name = names[v.id];
            if (const size_t u = name.find("_1"); u != std::string::npos && u + 2 == name.size()) {
                name.resize(u);
            }
            out.bindings.push_back({b->second, type, name});
        }
    }
    return true;
}

} // namespace

bool Built(const std::string& dir, const Rules& r) {
    return bool(std::ifstream(dir + "/" + r.folder + "t1080_m0/initializer.bin"));
}

/// The model's rules: BB_FSR411_VARIANT (int8, fp8, fp8emu, navi2, lite, lite_exact, lite_lossy),
/// else Features::model, else by the GPU; each only where its sets are built and the device runs it.
const Rules* Choose(const std::string& dir, const Features& f) {
    const char* env = bb_env("BB_FSR411_VARIANT");
    std::string wanted = env && *env ? env : f.model;
    if (wanted == "int8_rdna2") wanted = "navi2";
    if (wanted == "int8_lite") wanted = "lite";
    const bool fp8 = f.fp8_matrices && Built(dir, kFp8);
    const bool fp8emu = f.fp16_matrices && Built(dir, kFp8Emulated);
    if (wanted == "fp8" && (fp8 || fp8emu)) return fp8 ? &kFp8 : &kFp8Emulated;
    if (wanted == "fp8emu" && fp8emu) return &kFp8Emulated;
    if (wanted == "navi2" && Built(dir, kNavi2)) return &kNavi2;
    if (wanted == "lite" && Built(dir, kLite)) return &kLite;
    if (wanted == "lite_exact" && Built(dir, kLiteExact)) return &kLiteExact;
    if (wanted == "lite_lossy" && Built(dir, kLiteLossy)) return &kLiteLossy;
    if (wanted == "int8" && Built(dir, kInt8)) return &kInt8;
    // Auto (or a model not built): FP8 with FP8 matrices, else INT8. (Not yet the 4.1.2 models as
    // AMD's driver picks them: the Lite model drew garbage on a Steam Deck, 2026-10-23.)
    if (fp8) return &kFp8;
    if (!Built(dir, kInt8)) {
        for (const Rules* r : {&kNavi2, &kLite}) {
            if (Built(dir, *r)) return r;
        }
    }
    return &kInt8;
}

// ---- implementation ---------------------------------------------------------------------------

struct Upscaler::Impl {
    VkPhysicalDevice physical;
    VkDevice device;
    std::string dir;
    const Rules* rules = &kInt8;
    std::string error;
    VkPhysicalDeviceMemoryProperties memory{};
    VkDeviceSize ubo_align = 256;
    PFN_vkCmdPushDescriptorSetKHR push_descriptors = nullptr;

    // Current set and sizes.
    std::string set;
    uint32_t out_w = 0, out_h = 0;
    bool ready = false;
    bool uploaded = false;

    struct Pass {
        Reflection refl;
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };
    std::array<Pass, kPassCount> passes{};
    VkSampler linear_clamp = VK_NULL_HANDLE;

    struct Img {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    Img recurrent, history, reprojected, mlsr_output, exposure, exposure_identity, spd_atomic, spd_mip5;
    struct Buf {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        void* mapped = nullptr;
    };
    Buf scratch, initializer, staging, ubo, tensor_ubo;
    std::vector<uint8_t> initializer_data;
    uint64_t frame_index = 0;
    float previous_pre_exposure = 0.0f;
    // BB_FSR4_PROFILE=1: GPU time per pass, read when a ring slot is reused, printed every 300 frames.
    VkQueryPool profile_pool = VK_NULL_HANDLE;
    float period_ns = 1.0f;
    std::array<uint32_t, kFramesInFlight> profile_count{};
    std::array<std::array<uint8_t, kPassCount>, kFramesInFlight> profile_pass{};
    std::array<double, kPassCount> profile_ms{};
    uint64_t profile_frames = 0;
    /// The INT8 postpass with its stores through workgroup memory (postpass.spv, postpass_lds.py):
    /// 2.3x faster on RDNA3, but 1.4x slower on RDNA2 (Steam Deck: 1.75 vs 1.24 ms at 1280x800),
    /// which runs the original (postpass_orig.spv). RDNA3 and later have cooperative matrices.
    /// BB_FSR411_POSTPASS=lds or orig picks one.
    bool lds_postpass = true;
    /// BB_FSR411_SKIP_EMPTY_BORDER=0: record the _post dispatch even when its border region has no
    /// cells (the shader's own bounds check would return every thread; for the current tiers the
    /// halo always has cells, so the guard is inert until a model has an empty border).
    bool skip_empty_border = true;

    Impl(VkPhysicalDevice p, VkDevice d, std::string dir_, Features features)
        : physical{p}, device{d}, dir{std::move(dir_)} {
        const char* postpass = bb_env("BB_FSR411_POSTPASS");
        lds_postpass = postpass && *postpass ? std::string_view{postpass} != "orig"
                                             : features.fp16_matrices;
        skip_empty_border = !bb_env_off("BB_FSR411_SKIP_EMPTY_BORDER");
        rules = Choose(dir, features);
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(physical, &props);
        ubo_align = std::max<VkDeviceSize>(256, props.limits.minUniformBufferOffsetAlignment);
        push_descriptors = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
            vkGetDeviceProcAddr(device, "vkCmdPushDescriptorSetKHR"));
        period_ns = props.limits.timestampPeriod;
        if (bb_env_on("BB_FSR4_PROFILE")) {
            VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qci.queryCount = kFramesInFlight * (kPassCount + 1);
            if (vkCreateQueryPool(device, &qci, nullptr, &profile_pool) != VK_SUCCESS) {
                profile_pool = VK_NULL_HANDLE;
            }
        }
    }

    void CollectProfile(uint32_t slot) {
        const uint32_t count = profile_count[slot];
        if (!profile_pool || !count) {
            return;
        }
        profile_count[slot] = 0;
        std::array<uint64_t, kPassCount + 1> ts{};
        if (vkGetQueryPoolResults(device, profile_pool, slot * (kPassCount + 1), count + 1,
                                  sizeof(ts), ts.data(), 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
            return;
        }
        for (uint32_t i = 0; i < count; ++i) {
            profile_ms[profile_pass[slot][i]] += double(ts[i + 1] - ts[i]) * period_ns * 1e-6;
        }
        if (++profile_frames % 300) {
            return;
        }
        double total = 0.0;
        for (double ms : profile_ms) total += ms;
        std::printf("FSR 4.1.1 profile: %.3f ms/frame\n", total / 300.0);
        for (uint32_t p = 0; p < kPassCount; ++p) {
            if (profile_ms[p] > 0.0) {
                std::printf("  %6.3f ms/frame  %s\n", profile_ms[p] / 300.0, rules->passes[p].name);
            }
            profile_ms[p] = 0.0;
        }
        std::fflush(stdout);
    }

    ~Impl() {
        Destroy();
        if (profile_pool) vkDestroyQueryPool(device, profile_pool, nullptr);
    }

    uint32_t MemoryType(uint32_t bits, VkMemoryPropertyFlags flags) const {
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & flags) == flags) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    bool Allocate(VkMemoryRequirements req, VkMemoryPropertyFlags flags, VkDeviceMemory& out) {
        const uint32_t type_idx = MemoryType(req.memoryTypeBits, flags);
        if (type_idx == UINT32_MAX) {
            error = "no memory type";
            return false;
        }
        const VkMemoryAllocateInfo alloc_ci{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = nullptr,
            .allocationSize = req.size,
            .memoryTypeIndex = type_idx,
        };
        if (vkAllocateMemory(device, &alloc_ci, nullptr, &out) != VK_SUCCESS) {
            error = "out of memory";
            return false;
        }
        return true;
    }

    bool MakeBuffer(Buf& b, VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
        const VkBufferCreateInfo buf_ci{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = size,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        };
        if (vkCreateBuffer(device, &buf_ci, nullptr, &b.buffer) != VK_SUCCESS) {
            error = "buffer creation failed";
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, b.buffer, &req);
        const VkMemoryPropertyFlags mem_flags =
            host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                 : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if (!Allocate(req, mem_flags, b.memory) ||
            vkBindBufferMemory(device, b.buffer, b.memory, 0) != VK_SUCCESS) {
            return false;
        }
        b.size = size;
        if (host && vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped) != VK_SUCCESS) {
            error = "map failed";
            return false;
        }
        return true;
    }

    bool MakeImage(Img& img, VkFormat format, uint32_t w, uint32_t h) {
        const VkImageCreateInfo img_ci{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = VkExtent3D{w, h, 1U},
            .mipLevels = 1U,
            .arrayLayers = 1U,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        if (vkCreateImage(device, &img_ci, nullptr, &img.image) != VK_SUCCESS) {
            error = "image creation failed";
            return false;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device, img.image, &req);
        if (!Allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, img.memory) ||
            vkBindImageMemory(device, img.image, img.memory, 0) != VK_SUCCESS) {
            return false;
        }
        const VkImageViewCreateInfo view_ci{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = img.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format,
            .components = {},
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U},
        };
        if (vkCreateImageView(device, &view_ci, nullptr, &img.view) != VK_SUCCESS) {
            error = "image view creation failed";
            return false;
        }
        return true;
    }

    void FreeImage(Img& img) {
        if (img.view) vkDestroyImageView(device, img.view, nullptr);
        if (img.image) vkDestroyImage(device, img.image, nullptr);
        if (img.memory) vkFreeMemory(device, img.memory, nullptr);
        img = {};
    }

    void FreeBuffer(Buf& b) {
        if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
        if (b.memory) vkFreeMemory(device, b.memory, nullptr);
        b = {};
    }

    void Destroy() {
        for (Pass& p : passes) {
            if (p.pipeline) vkDestroyPipeline(device, p.pipeline, nullptr);
            if (p.layout) vkDestroyPipelineLayout(device, p.layout, nullptr);
            if (p.set_layout) vkDestroyDescriptorSetLayout(device, p.set_layout, nullptr);
            p = {};
        }
        if (linear_clamp) vkDestroySampler(device, linear_clamp, nullptr);
        profile_count = {};
        linear_clamp = VK_NULL_HANDLE;
        for (Img* img : {&recurrent, &history, &reprojected, &mlsr_output, &exposure,
                         &exposure_identity, &spd_atomic, &spd_mip5}) {
            FreeImage(*img);
        }
        for (Buf* b : {&scratch, &initializer, &staging, &ubo, &tensor_ubo}) {
            FreeBuffer(*b);
        }
        ready = false;
        uploaded = false;
        set.clear();
    }

    bool LoadPass(uint32_t index) {
        std::vector<uint8_t> bytes;
        const char* name = rules->passes[index].name;
        std::string path = dir + "/" + rules->folder + set + "/" + name + ".spv";
        if (!lds_postpass && std::string_view{name} == "postpass") {
            const std::string orig = dir + "/" + rules->folder + set + "/postpass_orig.spv";
            if (std::ifstream(orig)) {
                path = orig;
            }
        }
        if (!ReadFile(path, bytes) || bytes.size() % 4) {
            error = "missing " + path + " (tools/fsr4cap: capture and extract the FSR 4.1.1 assets)";
            return false;
        }
        std::vector<uint32_t> words(bytes.size() / 4);
        std::memcpy(words.data(), bytes.data(), bytes.size());
        Pass& p = passes[index];
        if (!Reflect(words, p.refl, error)) {
            error = path + ": " + error;
            return false;
        }
        std::vector<VkDescriptorSetLayoutBinding> dsl_bindings;
        dsl_bindings.reserve(p.refl.bindings.size());
        for (const Binding& b : p.refl.bindings) {
            dsl_bindings.push_back(VkDescriptorSetLayoutBinding{
                .binding = b.binding,
                .descriptorType = b.type,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                .pImmutableSamplers =
                    (b.type == VK_DESCRIPTOR_TYPE_SAMPLER) ? &linear_clamp : nullptr,
            });
        }
        const VkDescriptorSetLayoutCreateInfo set_ci{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
            .bindingCount = uint32_t(dsl_bindings.size()),
            .pBindings = dsl_bindings.data(),
        };
        if (vkCreateDescriptorSetLayout(device, &set_ci, nullptr, &p.set_layout) != VK_SUCCESS) {
            error = path + ": layout or module creation failed";
            return false;
        }
        const VkPipelineLayoutCreateInfo pipe_layout_ci{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .setLayoutCount = 1,
            .pSetLayouts = &p.set_layout,
            .pushConstantRangeCount = 0,
            .pPushConstantRanges = nullptr,
        };
        const VkShaderModuleCreateInfo mod_ci{
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .codeSize = bytes.size(),
            .pCode = words.data(),
        };
        VkShaderModule shader_mod = VK_NULL_HANDLE;
        if (vkCreatePipelineLayout(device, &pipe_layout_ci, nullptr, &p.layout) != VK_SUCCESS ||
            vkCreateShaderModule(device, &mod_ci, nullptr, &shader_mod) != VK_SUCCESS) {
            error = path + ": layout or module creation failed";
            return false;
        }
        const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_ci{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            .pNext = nullptr,
            .requiredSubgroupSize = 32,
        };
        const VkPipelineShaderStageCreateFlags stage_flags =
            (p.refl.matrices && (p.refl.local_size[0] % 32 == 0))
                ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
                : 0u;
        const VkComputePipelineCreateInfo pipe_ci{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage =
                VkPipelineShaderStageCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .pNext = p.refl.matrices ? &subgroup_ci : nullptr,
                    .flags = stage_flags,
                    .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                    .module = shader_mod,
                    .pName = p.refl.entry.c_str(),
                    .pSpecializationInfo = nullptr,
                },
            .layout = p.layout,
            .basePipelineHandle = VK_NULL_HANDLE,
            .basePipelineIndex = -1,
        };
        const VkResult r =
            vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipe_ci, nullptr, &p.pipeline);
        vkDestroyShaderModule(device, shader_mod, nullptr);
        if (r != VK_SUCCESS) {
            error = path + ": pipeline creation failed (" + std::to_string(int(r)) + ")";
            return false;
        }
        return true;
    }

    bool Create(const std::string& wanted, uint32_t ow, uint32_t oh, bool tier2160) {
        Destroy();
        if (!push_descriptors) {
            error = "VK_KHR_push_descriptor is required";
            return false;
        }
        set = wanted;
        out_w = ow;
        out_h = oh;
        const VkSamplerCreateInfo samp_ci{
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .magFilter = VK_FILTER_LINEAR,
            .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .mipLodBias = 0.0f,
            .anisotropyEnable = VK_FALSE,
            .maxAnisotropy = 1.0f,
            .compareEnable = VK_FALSE,
            .compareOp = VK_COMPARE_OP_NEVER,
            .minLod = 0.0f,
            .maxLod = VK_LOD_CLAMP_NONE,
            .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            .unnormalizedCoordinates = VK_FALSE,
        };
        if (vkCreateSampler(device, &samp_ci, nullptr, &linear_clamp) != VK_SUCCESS) {
            error = "sampler creation failed";
            return false;
        }
        for (uint32_t i = 0; i < rules->pass_count; ++i) {
            if (!LoadPass(i)) {
                return false;
            }
        }
        const std::string weights = dir + "/" + rules->folder + set + "/initializer.bin";
        if (!ReadFile(weights, initializer_data) || initializer_data.size() != rules->initializer_size) {
            error = "missing or wrong " + weights;
            return false;
        }
        const char* scratch_env = bb_env("BB_FSR411_SCRATCH");
        VkDeviceSize scratch_size = rules->scratch[tier2160 ? 1 : 0];
        if (scratch_env) {
            const VkDeviceSize requested = VkDeviceSize(strtoull(scratch_env, nullptr, 0));
            if (requested >= scratch_size) {
                scratch_size = requested;
            } else {
                std::fprintf(stderr,
                             "Fsr411: BB_FSR411_SCRATCH %llu is below the model's %llu; using %llu\n",
                             (unsigned long long)requested, (unsigned long long)scratch_size,
                             (unsigned long long)scratch_size);
            }
        }
        if (!MakeImage(recurrent, VK_FORMAT_R8G8B8A8_UNORM, ow, oh) ||
            !MakeImage(history, VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh) ||
            !MakeImage(reprojected, VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh) ||
            !MakeImage(mlsr_output, VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh) ||
            !MakeImage(exposure, VK_FORMAT_R32_SFLOAT, 2, 1) ||
            !MakeImage(exposure_identity, VK_FORMAT_R32_SFLOAT, 2, 1) ||
            !MakeImage(spd_atomic, VK_FORMAT_R32_UINT, 1, 1) ||
            !MakeImage(spd_mip5, VK_FORMAT_R32_SFLOAT, CeilDiv(ow, 16), CeilDiv(oh, 16)) ||
            !MakeBuffer(scratch, scratch_size,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false) ||
            !MakeBuffer(initializer, rules->initializer_size,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false) ||
            !MakeBuffer(staging, rules->initializer_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true) ||
            !MakeBuffer(ubo, kFramesInFlight * 4 * ubo_align, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true) ||
            !MakeBuffer(tensor_ubo, 512, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true)) {
            return false;
        }
        std::memcpy(staging.mapped, initializer_data.data(), initializer_data.size());
        // Tensor sizes (17 x uint4): levels of the output aligned to 8.
        const uint32_t aw = (ow + 7) & ~7u, ah = (oh + 7) & ~7u;
        auto* sizes = static_cast<uint32_t*>(tensor_ubo.mapped);
        std::memset(sizes, 0, 512);
        for (uint32_t i = 0; i < 17; ++i) {
            const uint8_t shift = rules->tensor_shift[i];
            if (shift != kNoTensor) {
                sizes[i * 4 + 0] = aw >> shift;
                sizes[i * 4 + 1] = ah >> shift;
            }
        }
        ready = true;
        previous_pre_exposure = 0.0f;
        return true;
    }

    /// First frame after creation: weights, cleared state.
    void Upload(VkCommandBuffer cmd) {
        const VkImageSubresourceRange color_sub{VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U};
        std::vector<VkImageMemoryBarrier> init_barriers;
        for (Img* img : {&recurrent, &history, &reprojected, &mlsr_output, &exposure,
                         &exposure_identity, &spd_atomic, &spd_mip5}) {
            init_barriers.push_back(VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = img->image,
                .subresourceRange = color_sub,
            });
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, uint32_t(init_barriers.size()),
                             init_barriers.data());
        const VkClearColorValue zero{}, one{{1.0f, 1.0f, 1.0f, 1.0f}};
        for (Img* img :
             {&recurrent, &history, &reprojected, &mlsr_output, &exposure, &spd_atomic, &spd_mip5}) {
            vkCmdClearColorImage(cmd, img->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &color_sub);
        }
        vkCmdClearColorImage(cmd, exposure_identity.image, VK_IMAGE_LAYOUT_GENERAL, &one, 1,
                             &color_sub);
        vkCmdFillBuffer(cmd, scratch.buffer, 0, VK_WHOLE_SIZE, 0);
        const VkBufferCopy copy_region{0, 0, rules->initializer_size};
        vkCmdCopyBuffer(cmd, staging.buffer, initializer.buffer, 1, &copy_region);
        const VkMemoryBarrier post_upload{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &post_upload, 0, nullptr, 0,
                             nullptr);
        uploaded = true;
    }

    static std::string SetName(bool ultra_performance, uint32_t ow, uint32_t oh) {
        return std::string(ow > 1920 || oh > 1080 ? "t2160" : "t1080") + (ultra_performance ? "_m1" : "_m0");
    }

    bool Record(const Frame& f) {
        error.clear();
        const uint32_t ow = f.output.width, oh = f.output.height;
        const uint32_t rw = f.render_width, rh = f.render_height;
        if (!ow || !oh || !rw || !rh || rw > ow || rh > oh || ow > 3840 || oh > 2160) {
            error = "unsupported size " + std::to_string(rw) + "x" + std::to_string(rh) + " -> " +
                    std::to_string(ow) + "x" + std::to_string(oh);
            return false;
        }
        const bool tier2160 = ow > 1920 || oh > 1080;
        const std::string wanted = std::string(tier2160 ? "t2160" : "t1080") +
                                   (f.ultra_performance ? "_m1" : "_m0");
        if (!ready || wanted != set || ow != out_w || oh != out_h) {
            if (!Create(wanted, ow, oh, tier2160)) {
                Destroy();
                return false;
            }
        }
        const VkCommandBuffer cmd = f.cmdbuf;
        if (!uploaded) {
            Upload(cmd);
        }

        // Clear recurrent buffers on scene change to prevent white screen / corruption
        // from stale temporal data from the previous scene.
        if (f.reset) {
            const VkMemoryBarrier pre_clear{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre_clear, 0, nullptr, 0,
                                 nullptr);
            const VkImageSubresourceRange color_sub{VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U};
            const VkClearColorValue zero{};
            for (Img* img : {&recurrent, &history, &reprojected}) {
                vkCmdClearColorImage(cmd, img->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1,
                                     &color_sub);
            }
            const VkMemoryBarrier post_clear{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &post_clear, 0, nullptr,
                                 0, nullptr);
            std::printf("FSR 4.1.1: cleared recurrent buffers on reset (scene change)\n");
        }

        const uint32_t aw = (ow + 7) & ~7u, ah = (oh + 7) & ~7u;
        const float pre_exposure = f.pre_exposure > 0.0f ? f.pre_exposure : 1.0f;

        // Reset state on scene change: previous exposure must match the new scene, not the old one.
        if (f.reset) {
            previous_pre_exposure = 0.0f;
        }

        // Constant buffers of this frame: MLSR, SPD, RCAS. A caller that records on more than
        // one thread assigns the slot in submission order (Frame::ring_slot).
        const uint32_t ring = f.ring_slot < kFramesInFlight
                                  ? f.ring_slot
                                  : uint32_t(frame_index++ % kFramesInFlight);
        const VkDeviceSize slot = ring * 4 * ubo_align;
        CollectProfile(ring);
        const uint32_t query_base = ring * (kPassCount + 1);
        uint32_t profiled = 0;
        if (profile_pool) {
            vkCmdResetQueryPool(cmd, profile_pool, query_base, kPassCount + 1);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profile_pool, query_base);
        }
        auto* base = static_cast<uint8_t*>(ubo.mapped) + slot;
        struct Mlsr {
            float inv_size[2], scale[2], inv_scale[2], jitter[2], mv_scale[2], tex_size[2],
                max_render_size[2], mv_jitter_cancellation[2];
            uint32_t width, height, reset, width_lr, height_lr;
            float pre_exposure, previous_pre_exposure;
            uint32_t rcas_enabled;
            float rcas_sharpness, pad;
        } mlsr{};
        mlsr.inv_size[0] = 1.0f / float(ow);
        mlsr.inv_size[1] = 1.0f / float(oh);
        mlsr.scale[0] = float(ow) / float(rw);
        mlsr.scale[1] = float(oh) / float(rh);
        // As the DLL: the reciprocal of the scale (not rw / ow, which differs in the last bit).
        mlsr.inv_scale[0] = 1.0f / mlsr.scale[0];
        mlsr.inv_scale[1] = 1.0f / mlsr.scale[1];
        mlsr.jitter[0] = f.jitter[0];
        mlsr.jitter[1] = f.jitter[1];
        mlsr.mv_scale[0] = f.motion_scale[0] / float(rw);
        mlsr.mv_scale[1] = f.motion_scale[1] / float(rh);
        mlsr.tex_size[0] = mlsr.max_render_size[0] = float(ow);
        mlsr.tex_size[1] = mlsr.max_render_size[1] = float(oh);
        mlsr.width = ow;
        mlsr.height = oh;
        mlsr.reset = f.reset ? 1u : 0u;
        mlsr.width_lr = rw;
        mlsr.height_lr = rh;
        mlsr.pre_exposure = pre_exposure;
        mlsr.previous_pre_exposure = previous_pre_exposure;
        mlsr.rcas_enabled = f.sharpen ? 1u : 0u;
        mlsr.rcas_sharpness = f.sharpness;
        std::memcpy(base, &mlsr, sizeof(mlsr));
        struct Spd {
            uint32_t mips, work_groups, offset[2];
            float inv_input_size[2], pre_exposure, pad;
        } spd{};
        for (uint32_t m = std::max(rw, rh); m > 1 && spd.mips < 12; m >>= 1) {
            ++spd.mips;
        }
        spd.work_groups = CeilDiv(rw, 64) * CeilDiv(rh, 64);
        spd.inv_input_size[0] = 1.0f / float(rw);
        spd.inv_input_size[1] = 1.0f / float(rh);
        spd.pre_exposure = pre_exposure;
        std::memcpy(base + ubo_align, &spd, sizeof(spd));
        struct Rcas {
            uint32_t config[4];
            float pre_exposure;
            uint32_t pad[3];
        } rcas{};
        const float amount = std::clamp(f.sharpness, 0.0f, 1.0f);
        const float linear = std::exp2(-(2.0f - 2.0f * amount));
        std::memcpy(&rcas.config[0], &linear, 4);
        rcas.config[1] = uint32_t(FloatToHalf(linear)) | (uint32_t(FloatToHalf(linear)) << 16);
        rcas.pre_exposure = pre_exposure;
        std::memcpy(base + 2 * ubo_align, &rcas, sizeof(rcas));
        previous_pre_exposure = pre_exposure;

        const Img& exposure_image = f.auto_exposure ? exposure : exposure_identity;
        const Image* const final_output = &f.output;

        const VkMemoryBarrier between{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        // Earlier work of the caller on the inputs (render, copies) is the caller's barrier.
        for (uint32_t index = 0; index < rules->pass_count; ++index) {
            const PassDesc& desc = rules->passes[index];
            const std::string name = desc.name;
            if ((name == "spd" && !f.auto_exposure) ||
                (name == "rcas" && (!f.sharpen || f.skip_rcas))) {
                continue;
            }
            const Pass& p = passes[index];
            if (desc.kind == Kind::Border && skip_empty_border) {
                const uint32_t level = desc.level;
                if (!BorderThreads(aw >> level, ah >> level, (tier2160 ? 3840u : 1920u) >> level,
                                   (tier2160 ? 2160u : 1080u) >> level, rules->post_align)) {
                    continue;
                }
            }
            std::vector<VkWriteDescriptorSet> writes;
            std::vector<VkDescriptorImageInfo> images;
            std::vector<VkDescriptorBufferInfo> buffers;
            images.reserve(p.refl.bindings.size());
            buffers.reserve(p.refl.bindings.size());
            const auto add_image_write = [&](uint32_t binding_slot, VkDescriptorType dtype,
                                             VkImageView view) {
                images.push_back(VkDescriptorImageInfo{
                    .sampler = VK_NULL_HANDLE,
                    .imageView = view,
                    .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                });
                writes.push_back(VkWriteDescriptorSet{
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstBinding = binding_slot,
                    .descriptorCount = 1,
                    .descriptorType = dtype,
                    .pImageInfo = &images.back(),
                });
            };
            const auto add_buffer_write = [&](uint32_t binding_slot, VkDescriptorType dtype,
                                              VkBuffer buf, VkDeviceSize offset,
                                              VkDeviceSize range) {
                buffers.push_back(VkDescriptorBufferInfo{
                    .buffer = buf,
                    .offset = offset,
                    .range = range,
                });
                writes.push_back(VkWriteDescriptorSet{
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstBinding = binding_slot,
                    .descriptorCount = 1,
                    .descriptorType = dtype,
                    .pBufferInfo = &buffers.back(),
                });
            };
            const auto resolve_by_name = [&](const Binding& b) -> bool {
                const std::string_view n = b.name;
                if (n == "r_input_color") add_image_write(b.binding, b.type, f.color.view);
                else if (n == "r_velocity") add_image_write(b.binding, b.type, f.motion.view);
                else if (n == "r_depth") add_image_write(b.binding, b.type, f.depth.view);
                else if (n == "r_history_color" || n == "rw_history_color")
                    add_image_write(b.binding, b.type, history.view);
                else if (n == "r_reprojected_color" || n == "rw_reprojected_color")
                    add_image_write(b.binding, b.type, reprojected.view);
                else if (n == "r_recurrent_0" || n == "rw_recurrent_0")
                    add_image_write(b.binding, b.type, recurrent.view);
                else if (n == "r_auto_exposure_texture")
                    add_image_write(b.binding, b.type, exposure_image.view);
                else if (n == "rw_auto_exposure_texture")
                    add_image_write(b.binding, b.type, exposure.view);
                else if (n == "rw_spd_global_atomic")
                    add_image_write(b.binding, b.type, spd_atomic.view);
                else if (n == "rw_autoexp_mip_5")
                    add_image_write(b.binding, b.type, spd_mip5.view);
                else if (n == "rw_mlsr_output_color")
                    add_image_write(b.binding, b.type,
                                    f.sharpen ? mlsr_output.view : final_output->view);
                else if (n == "r_rcas_input")
                    add_image_write(b.binding, b.type, mlsr_output.view);
                else if (n == "rw_rcas_output")
                    add_image_write(b.binding, b.type, final_output->view);
                else if (n == "ScratchBuffer")
                    add_buffer_write(b.binding, b.type, scratch.buffer, 0, VK_WHOLE_SIZE);
                else if (n == "InitializerBuffer")
                    add_buffer_write(b.binding, b.type, initializer.buffer, 0, VK_WHOLE_SIZE);
                else if (n == "MLSR_Optimized_Constants")
                    add_buffer_write(b.binding, b.type, ubo.buffer, slot, sizeof(Mlsr));
                else if (n == "AutoExposureSPDConstants")
                    add_buffer_write(b.binding, b.type, ubo.buffer, slot + ubo_align, sizeof(Spd));
                else if (n == "cbRCAS")
                    add_buffer_write(b.binding, b.type, ubo.buffer, slot + 2 * ubo_align,
                                     sizeof(Rcas));
                else if (n == "CsTensorSizes")
                    add_buffer_write(b.binding, b.type, tensor_ubo.buffer, 0, 272);
                else
                    return false;
                return true;
            };
            const auto resolve_stripped = [&](const Binding& b) -> bool {
                // Stripped DXIL (e.g. cyboman 4.1.2l-exact / 4.1.2l-lossy): bind by slot index.
                const uint32_t bind = b.binding;
                switch (b.type) {
                case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
                    switch (bind) {
                    case 0: add_image_write(bind, b.type, history.view); return true;
                    case 1: add_image_write(bind, b.type, f.motion.view); return true;
                    case 2: add_image_write(bind, b.type, f.depth.view); return true;
                    case 3: add_image_write(bind, b.type, f.color.view); return true;
                    case 4: add_image_write(bind, b.type, recurrent.view); return true;
                    case 9: add_image_write(bind, b.type, reprojected.view); return true;
                    case 17: add_image_write(bind, b.type, exposure_image.view); return true;
                    case 18: add_image_write(bind, b.type, mlsr_output.view); return true;
                    default:
                        error = name + ": unknown sampled image binding " + std::to_string(bind);
                        return false;
                    }
                case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                    switch (bind) {
                    case 32: add_image_write(bind, b.type, spd_atomic.view); return true;
                    case 33:
                        add_image_write(bind, b.type,
                                        desc.kind == Kind::Spd ? spd_mip5.view : history.view);
                        return true;
                    case 34:
                        add_image_write(bind, b.type,
                                        desc.kind == Kind::Spd
                                            ? exposure.view
                                            : (f.sharpen ? mlsr_output.view : final_output->view));
                        return true;
                    case 35: add_image_write(bind, b.type, reprojected.view); return true;
                    case 38: add_image_write(bind, b.type, recurrent.view); return true;
                    case 43: add_image_write(bind, b.type, final_output->view); return true;
                    default:
                        error = name + ": unknown storage image binding " + std::to_string(bind);
                        return false;
                    }
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                    if (bind == 18) {
                        add_buffer_write(bind, b.type, initializer.buffer, 0, VK_WHOLE_SIZE);
                        return true;
                    }
                    if (bind == 43) {
                        add_buffer_write(bind, b.type, scratch.buffer, 0, VK_WHOLE_SIZE);
                        return true;
                    }
                    error = name + ": unknown storage buffer binding " + std::to_string(bind);
                    return false;
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                    if (bind == 64) {
                        if (desc.kind == Kind::Spd) {
                            add_buffer_write(bind, b.type, ubo.buffer, slot + ubo_align,
                                             sizeof(Spd));
                        } else if (desc.kind == Kind::Rcas) {
                            add_buffer_write(bind, b.type, ubo.buffer, slot + 2 * ubo_align,
                                             sizeof(Rcas));
                        } else {
                            add_buffer_write(bind, b.type, tensor_ubo.buffer, 0, 272);
                        }
                        return true;
                    }
                    if (bind == 65) {
                        add_buffer_write(bind, b.type, ubo.buffer, slot, sizeof(Mlsr));
                        return true;
                    }
                    error = name + ": unknown uniform buffer binding " + std::to_string(bind);
                    return false;
                default:
                    error = name + ": unknown binding " + std::to_string(bind);
                    return false;
                }
            };
            for (const Binding& b : p.refl.bindings) {
                if (b.type == VK_DESCRIPTOR_TYPE_SAMPLER) {
                    continue; // immutable
                }
                if (resolve_by_name(b)) {
                    continue;
                }
                if (b.name.empty() || b.name == "SSBO") {
                    if (!resolve_stripped(b)) {
                        return false;
                    }
                } else {
                    error = name + ": unknown resource " + b.name;
                    return false;
                }
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
            push_descriptors(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, uint32_t(writes.size()),
                             writes.data());
            uint32_t gx = 1, gy = 1;
            switch (desc.kind) {
            case Kind::Spd:
                gx = CeilDiv(rw, 64);
                gy = CeilDiv(rh, 64);
                break;
            case Kind::Rcas:
                gx = CeilDiv(aw, 16);
                gy = CeilDiv(ah, 16);
                break;
            case Kind::Prepass:
            case Kind::Postpass:
                gx = CeilDiv(aw, desc.tile[0]);
                gy = CeilDiv(ah, desc.tile[1]);
                break;
            case Kind::Border: {
                // Clears the border of a tensor: threads as the shader counts them (it stops the
                // rest) from the tensor size and the tier's allocation (aligned).
                const uint32_t level = desc.level;
                const uint32_t threads =
                    BorderThreads(aw >> level, ah >> level, (tier2160 ? 3840u : 1920u) >> level,
                                  (tier2160 ? 2160u : 1080u) >> level, rules->post_align);
                gx = CeilDiv(threads, p.refl.local_size[0]);
                break;
            }
            case Kind::Model:
                if ((rules == &kLiteExact || rules == &kLiteLossy) &&
                    std::string_view{desc.name} == "pass1") {
                    gx = CeilDiv(aw >> desc.level, 64) * 2;
                } else {
                    gx = CeilDiv(aw >> desc.level, desc.tile[0]);
                }
                gy = CeilDiv(ah >> desc.level, desc.tile[1]);
                break;
            }
            vkCmdDispatch(cmd, gx, gy, 1);
            if (profile_pool) {
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, profile_pool,
                                    query_base + 1 + profiled);
                profile_pass[ring][profiled++] = uint8_t(index);
            }
            // Consecutive border clears (_post / _postb) write disjoint tensor levels.
            const bool next_is_border =
                f.lean && desc.kind == Kind::Border && index + 1 < rules->pass_count &&
                rules->passes[index + 1].kind == Kind::Border;
            if (!next_is_border) {
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &between, 0,
                                     nullptr, 0, nullptr);
            }
        }
        profile_count[ring] = profiled;
        return true;
    }
};

unsigned AvailableModels(const std::string& dir, const Features& f) {
    unsigned bits = 0;
    if ((f.fp8_matrices && Built(dir, kFp8)) || (f.fp16_matrices && Built(dir, kFp8Emulated))) {
        bits |= 1u << 1;
    }
    if (Built(dir, kInt8)) bits |= 1u << 2;
    if (Built(dir, kNavi2)) bits |= 1u << 3;
    if (Built(dir, kLite)) bits |= 1u << 4;
    if (Built(dir, kLiteExact)) bits |= 1u << 5;
    if (Built(dir, kLiteLossy)) bits |= 1u << 6;
    return bits;
}

Upscaler::Upscaler(VkPhysicalDevice physical, VkDevice device, std::string dir, Features features)
    : impl{std::make_unique<Impl>(physical, device, std::move(dir), features)} {}

Upscaler::~Upscaler() = default;

bool Upscaler::Build(bool ultra_performance, uint32_t output_width, uint32_t output_height) {
    impl->error.clear();
    if (!output_width || !output_height || output_width > 3840 || output_height > 2160) {
        impl->error = "unsupported output " + std::to_string(output_width) + "x" + std::to_string(output_height);
        return false;
    }
    if (!impl->Create(Impl::SetName(ultra_performance, output_width, output_height), output_width,
                      output_height, output_width > 1920 || output_height > 1080)) {
        impl->Destroy();
        return false;
    }
    return true;
}

bool Upscaler::Matches(bool ultra_performance, uint32_t output_width, uint32_t output_height) const {
    return impl->ready && impl->out_w == output_width && impl->out_h == output_height &&
           impl->set == Impl::SetName(ultra_performance, output_width, output_height);
}

bool Upscaler::Record(const Frame& frame) {
    return impl->Record(frame);
}

const std::string& Upscaler::Error() const noexcept {
    return impl->error;
}

const char* Upscaler::ModelName() const {
    return impl->rules->name;
}

std::string Upscaler::Describe() const {
    return std::string(impl->rules->name) + " " + impl->set + " output " + std::to_string(impl->out_w) +
           "x" + std::to_string(impl->out_h);
}

VkImageView Upscaler::MlsrOutputView() const noexcept {
    return impl->mlsr_output.view;
}

} // namespace Fsr411
