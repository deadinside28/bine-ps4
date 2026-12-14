// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the pipeline cache on disk (render/blob_store.h). Every translated permutation
// is stored as its SPIR-V ("<program hash>_<index>") and its metadata (the specialization and
// Info, by permutation hash); every pipeline as its key and what recreating it needs. At start
// the pipelines are preloaded (PipelineCache::WarmUp). Entries written by another build or for
// another GPU, or damaged, make the whole cache be rebuilt.
#pragma once

#include <atomic>
#include <vector>

#include "common/hash.h"
#include "common/types.h"
#ifndef BINE_TASK1_STANDALONE_TEST
#include "render/pipeline.h"
#include "render/shader_v2.h"
#endif
#include "shim/bb_env.h"
#include "shim/bine_host_bridge.h"

#ifdef BINE_TASK1_STANDALONE_TEST
namespace Vulkan::ShaderV2 {
[[nodiscard]] bool VsharpWritableOn();
[[nodiscard]] bool VsharpFmtNullOn();
[[nodiscard]] bool ReadyNestedSrtWanted();
} // namespace Vulkan::ShaderV2
#endif

namespace Shader {
struct Info;
struct StageSpecialization;
} // namespace Shader

namespace Vulkan::PipelineStore {

/// Increment the one whose layout changes.
constexpr u32 ShaderBinaryVersion = 30u; // BB_GCN_NAN: another translation of min/max and the rest
/// BB_SHADER_OPT=1 writes another cache version: its modules passed SPIRV-Tools -O. The high bit
/// keeps it out of the normal version's range (future normal versions must not collide).
/// Switching the flag invalidates the cache; the game's startup RebuildCaches (or bb-probe's copy
/// rebuild) regenerates it from the .in records, so the two paths do not mix modules.
constexpr u32 ShaderBinaryVersionOpt = ShaderBinaryVersion | 0x80000000u;
/// BB_SPEC_CONST=1: modules carry Vulkan specialization constants instead of the color-export
/// state. A third version keeps both switches' caches apart (the bits do not overlap).
constexpr u32 ShaderBinaryVersionSpecConst = ShaderBinaryVersion | 0x40000000u;
/// BB_GCN_NAN=1 translates another SPIR-V for the same programs: a fourth cache version, or the
/// first run with the switch would take the other rules' modules from the disk cache.
constexpr u32 ShaderBinaryVersionGcnNanBit = 0x20000000u;
constexpr u32 ShaderBinaryVersionGcnNan = ShaderBinaryVersion | ShaderBinaryVersionGcnNanBit;
// Also bump when resource discovery/flattening semantics change: native recipes may reuse
// Info/SRT metadata across module-only translator changes.
constexpr u32 ShaderMetaVersion = 8u;    // the object motion buffer addresses
constexpr u32 PipelineKeyVersion = 17u;  // 17: ComputePipeline::SerializationSupport carries the v2 module key, descriptors and Info (the old 4-byte dummy is gone; the header mismatch rebuilds the store); 16: v2 image specializations + v2 fragment motion vectors on by default; 7: GraphicsPipelineKey::v2_stages; 8: v2_backing; 9: v2_stages TableStageBit; 10: v2_stages FlatStageBit; 11: BB_SHADER_V2 on by default; 12: v2 fragment motion vectors; 13: refuse non-2D/LUT images and table image modifiers in v2; 14: refuse fs_motion by default and skybox pair b28f5a56/dda49e89
/// BB_SHADER_V2 module layout in the cache (descriptors, SPIR-V and the key's fields): bump when
/// the v2 translator's output or the descriptor record changes. The key of a v2 stage mixes it
/// in, so a bump makes the old modules and the pipeline keys naming them stale (they are skipped
/// and translated again), without discarding the old translator's cache.
// 2: FragmentInterface (inputs and VINTRP locations); 3: VM export discard (EXEC at the
// export) and EXEC-masked vector writeback; 4: the type notes on every regenerated fragment
// builtin; 5: the merged branch (3 and 4 were separate branches, so neither number alone names
// this layout); 6: the state-machine fallback, which emits SPIR-V for programs that used to be
// refused; 7: the compute descriptors carry their PushData::buf_offsets index; 8: a buffer
// store in a divergent block is guarded by the lane's EXEC bit; 9: that guard keeps the block's
// exit label (8 could produce an OpPhi parent naming a non-predecessor); 10: a store-only
// compute image is a format-less storage image (the guest T# view carries the format); 11: a VM
// export demotes only in a divergent block, so a shader with a full EXEC keeps the early-Z test
// 12: an address with a translation-time offset names a constant access-chain index (the driver
// combines the reads again), SGPR entry values come from PushData::ud_regs, and a device whose
// storage alignment is 4 bytes no longer adds the (zero) PushData::buf_offsets; 13: the Sample
// interpolation decoration declares the SampleRateShading capability; 14: buffer and LDS atomics
// in a divergent block are guarded by the lane's EXEC bit and merge a zero result through an
// OpPhi (an inactive lane's payload is the old, possibly undefined, register value);
// 15: V_SIN/V_COS multiply by 2π (GCN revolutions, as the old frontend does);
// 16: V_MADAK_F32 is fused, matching the old frontend's FPFma; 18: every module declares the
// stage's FP execution modes (denorm/round registers and the device's signed-zero/Inf/NaN
// preserve mode), as the old backend's modules do; a module without them runs in whatever FP
// mode the previous shader set, and the modes are part of the module key; 20: bindless images
// are read from one set-1 array per image type (plain 2D, 2D array/cube, depth compare);
// 24: the cache entry carries the vertex program's POS0 motion plan (the universal camera and
// instance history read it from the module; old entries have no plan and are translated again);
// 25: the record carries the upscale hints and a sampler descriptor its surface-UV flag;
// 26: rebuild cached v2 modules after restoring table+image_mods refusal and non-2D LUT gating;
// 27: the module declares the draw T#'s dimension and sampled type (ImageSpecialization).
// 28: coarse derivatives and the LOD clamp lower (BB_V2_IMAGE_MODS), formatted V# formats are
//     part of the module key and read through a BufferFormatFetcher, and a buffer slot above
//     NUM_BUFFERS is no longer refused on a host that needs no PushData::buf_offsets;
// 29: the table row may add gl_DrawID (Location 29 flat varying);
// 30: dual-source blending exports output 0's two indices; 31: software degamma, the
//     unnormalized-coordinate scaling and the user clip planes change the emitted code;
// 32: the image specialization's number conversion and a runtime sample offset change the code.
// 33: the debug section names the GCN program (OpString/OpSource "GCN_<stage>_<pgm_hash>") for
//     the shader-mod layer; a module cached before it has no name. The key is recomputed from the
//     record, so the translator hash alone does not reject the old file: this version does.
// 35: the set-1 image arrays cover every sampled class (1-D/3-D/cube/integer, BB_V2_BINDLESS_ALL)
//     and a descriptor record carries its array kind.
// 36: Ready read-only modules use raw user-data pushes and the guest-VA page table.
// 37: live image-less Ready selection and raw-UD translation mode.
// 38: Ready Set 2 image/sampler tables + Set 1 NonUniform lookup + verify miss counter.
// 39: 168-byte ReadyPushData (epoch + packed table masks) + full NonUniform image/sampler chain.
// 40: BB_V2_READY_VERTEX_PULL: Ready vertex modules may load fetch attributes themselves.
// 41: the lane branch's module changes: BB_V2_JITTER_SHADER adds a per-pass BDA scene-jitter shift
//     after object motion in vertex modules; BB_V2_VSHARP_WRITABLE/FMT_NULL let writable and
//     atomic v2 V# buffers bind in place (BB_V2_TABLE range-guarded stores/atomics; a store the
//     guard cannot wrap falls back to set-0), formatted V# skips the texel stream copy, and
//     null/zero-size V# reads zeros. A module record also stores the exact `elided_tcs_factors`
//     count, and PushData::buf_offsets is indexed by the buffer's dense ordinal among the plan's
//     Buffer resources, not by its plan slot (images/samplers advance a slot past NUM_BUFFERS,
//     which refused or aliased those programs on a host whose storage alignment needs offsets).
// 42: BB_V2_READY_TSHARP_INDEX: a Ready image/sampler module may read its bindless index from
//     the 232-byte push block (members 12..27) and fall back to the Set 2 hash lookup; the stage
//     state gains bit 14, so indexed and hash-only modules never share a key.
//     BB_V2_READY_SRT_DIRECT: a run of SRT words is read as one 16-byte load per 16-byte chunk
//     when the address is aligned (stage-state bit 13), so a wide-read module never shares a key
//     with a per-dword one.
// 43: Phase 1 SPIR-V quality: conditional SplitComputeWave sync + 1-rendezvous ballot ring
//     (BB_V2_COND_WAVE_SYNC, BB_V2_FAST_SPLIT_BALLOT), single-fetch u32-guarded wide table
//     BDA loads/stores (BB_V2_TABLE_OPT), and uniform push-constant bindless indexing
//     (BB_V2_UNIFORM_BINDLESS_PUSH).
// 44: Phase 2 SPIR-V quality: live-component filtering for scalar/buffer loads
//     (BB_V2_MEM_LIVE_WIDE), guarded second-dword read in fallback ReadyRead
//     (BB_V2_READY_GUARD_SECOND_DWORD), and dead-channel / single-mip gather_lz
//     optimization (BB_V2_GATHER_OPT).
// 45: Phase 3 SPIR-V quality: explicit SSA terminator operands + trivial/dead Phi pruning +
//     pure ALU CSE/DCE (BB_V2_SSA_OPT), loop-guard continuation structuring + self-phi skip
//     (BB_V2_CFG_STRUCT_OPT), Ready vertex pull u32 stride & lazy V# pointer (BB_V2_PULL_OPT),
//     and per-attribute hardware interpolation under manual_interpolation (BB_V2_SMART_INTERP).
// 46: Ready V2 module persistence in BlobStore::ShaderV2Module (BB_V2_READY_MODULE_CACHE=1) and
//     dynamic read-only BDA support in Ready graphics (BB_V2_READY_DYNAMIC_BDA=1).
// 47: Ready draw rows carry dynamic user clip-plane coefficients.
// 48: V2Ready::StageState includes BB_GPL_FS_DYNAMIC_SPEC bit (47) so =1/=0 caches never alias.
// 49: Exact V_CUBEID_F32 / V_CUBESC/TC cubemap synthesis + sequential VS semantic attribute locations.
// 50: Op::Copy + IsMemoryOp cubemap/3D synthesis, PA_CL_VS_OUT_CNTL bit 22 VS scan, 1-MRT FS motion.
// 51: 3D ResInfo.z synthesis (fixes false dim=2), BFS cubemap trace, direct VS attr nfmt + live sys VGPRs, Shdr CS meta.
// 52: 1x1 cube dummy, CS precompile.
// 53: CS StageHash alignment (FloatModesHash + std::nullopt formats), BB_V2_READY_MIP_BIAS scanner fix, HDR cube placeholder, CE ring/fine CE default on, multistage GPL PreRaster.
// 54: BB_V2_READY_UNIFIED_MIP_BIAS, CS FormatSalt alignment.
// 55: Unified Ready formats/pulled VS/image specs/compute/jitter + non-Ready GPL.
// 56: Multistage LS/ES precompile + compute read-write storage image synth.
// 57: Compute runtime V#[3] formatted buffer load/store (BB_V2_COMPUTE_FORMATTED).
constexpr u32 ShaderV2ModuleVersion = 58u;

/// The hash of the translator sources this build was made from (render/v2_translator_hash.cmake).
[[nodiscard]] u64 ShaderV2TranslatorHash();

/// The key of a v2 module: the stage hash (program, stage, draw state) plus the module version
/// and the translator's source hash (a build with another translator never loads these modules).
/// This is also the stage hash written into GraphicsPipelineKey, so a pipeline key names the
/// exact module it was built from.
[[nodiscard]] inline u64 ComputeShaderV2CodegenMaskUncached() {
    return (BineHost::V2DeferLaneSelect() ? 0x300000000ull : 0) ^
           (BineHost::V2LaneRegions() ? 0x400000000ull : 0) ^
           (ShaderV2::VsharpWritableOn() ? 0x500000000ull : 0) ^
           (ShaderV2::VsharpFmtNullOn() ? 0x600000000ull : 0) ^
           (BineHost::V2AccessWords() ? 0x800000000ull : 0) ^
           (BineHost::V2ExportF16Direct() ? 0x900000000ull : 0) ^
           (((bb_env_on("BB_V2_LOCAL_PREDICATE") != 0) ||
             (!bb_env_off("BB_V2_SSA_OPT") && !bb_env_off("BB_V2_LOCAL_PREDICATE")))
                ? 0x1000000000ull
                : 0) ^
           (!bb_env_off("BB_V2_STRUCTURED_EXEC") ? 0x2000000000ull : 0) ^
           ((!bb_env_off("BB_V2_STRUCTURED_EXEC") &&
             !bb_env_off("BB_V2_STRUCTURED_EXEC_LOOP"))
                ? 0x4000000000ull
                : 0) ^
           (ShaderV2::ReadyNestedSrtWanted() ? 0x8000000000ull : 0) ^
           (!bb_env_off("BB_V2_COND_WAVE_SYNC") ? 0x10000000000ull : 0) ^
           (!bb_env_off("BB_V2_FAST_SPLIT_BALLOT") ? 0x20000000000ull : 0) ^
           (!bb_env_off("BB_V2_TABLE_OPT") ? 0x40000000000ull : 0) ^
           (!bb_env_off("BB_V2_UNIFORM_BINDLESS_PUSH") ? 0x80000000000ull : 0) ^
           (!bb_env_off("BB_V2_MEM_LIVE_WIDE") ? 0x100000000000ull : 0) ^
           (!bb_env_off("BB_V2_READY_GUARD_SECOND_DWORD") ? 0x200000000000ull : 0) ^
           (!bb_env_off("BB_V2_GATHER_OPT") ? 0x400000000000ull : 0) ^
           (!bb_env_off("BB_V2_SSA_OPT") ? 0x10000ull : 0) ^
           (!bb_env_off("BB_V2_CFG_STRUCT_OPT") ? 0x20000ull : 0) ^
           (!bb_env_off("BB_V2_PULL_OPT") ? 0x40000ull : 0) ^
           (!bb_env_off("BB_V2_SMART_INTERP") ? 0x80000ull : 0) ^
           (bb_env_on("BB_V2_BRANCHLESS_TABLE_LOAD") ? 0x800000000000ull : 0) ^
           (bb_env_on("BB_V2_READONLY_SSBO_DECOR") ? 0x1000000000000ull : 0) ^
           (bb_env_on("BB_V2_SINK_BDA_ADDR") ? 0x2000000000000ull : 0) ^
           (bb_env_on("BB_V2_SCOPED_LOCAL_BALLOT") ? 0x4000000000000ull : 0) ^
           (!bb_env_off("BB_V2_CUBE_DUMMY") ? 0x8000000000000ull : 0);
}

/// Composite epoch combining `bb_env_cache_epoch()` and the active `BineGameHints` flag mask so
/// cached codegen masks and `ModuleEntry::cached_module_key` invalidate immediately on profile
/// selection or `bb_env_invalidate_cache()`.
[[nodiscard]] inline u64 ShaderV2ModuleKeyEpoch() noexcept {
    const BineGameHints* const h = BineHost::GameHints();
    const u64 hint_sig =
        h != nullptr ? (h->flags ^ (u64(h->render_quirks) << 32)) : 0ull;
    return (((u64(bb_env_cache_epoch()) << 32) ^ (hint_sig * 0xBF58476D1CE4E5B9ull)) ^
            0x9E3779B97F4A7C15ull) |
           1ull;
}

struct ShaderV2CodegenCacheState {
    std::atomic<u64> seq{0};
    std::atomic<u64> epoch{0};
    std::atomic<u64> salt{0};
    std::atomic<u64> translator_hash{0};
    std::atomic<bool> cache_enabled{true};
    std::atomic_flag write_lock = ATOMIC_FLAG_INIT;
};

[[nodiscard]] inline ShaderV2CodegenCacheState& GetShaderV2CodegenCacheState() noexcept {
    static ShaderV2CodegenCacheState state;
    return state;
}

[[nodiscard]] inline bool ShaderV2ModuleKeyCacheEnabled() noexcept {
    auto& st = GetShaderV2CodegenCacheState();
    const u64 cur_epoch = ShaderV2ModuleKeyEpoch();
    const u64 s1 = st.seq.load(std::memory_order_acquire);
    if (s1 != 0u && (s1 & 1u) == 0u && st.epoch.load(std::memory_order_acquire) == cur_epoch) {
        const bool en = st.cache_enabled.load(std::memory_order_acquire);
        if (st.seq.load(std::memory_order_acquire) == s1) {
            return en;
        }
    }
    return !bb_env_off("BB_V2_MODULE_KEY_CACHE");
}

[[nodiscard]] inline u64 ShaderV2ModuleKey(u64 stage_hash) {
    auto& st = GetShaderV2CodegenCacheState();
    const u64 cur_epoch = ShaderV2ModuleKeyEpoch();
    const u64 s1 = st.seq.load(std::memory_order_acquire);
    if (s1 != 0u && (s1 & 1u) == 0u && st.epoch.load(std::memory_order_acquire) == cur_epoch) {
        const bool enabled = st.cache_enabled.load(std::memory_order_acquire);
        const u64 cached_salt = st.salt.load(std::memory_order_acquire);
        const u64 cached_th = st.translator_hash.load(std::memory_order_acquire);
        if (st.seq.load(std::memory_order_acquire) == s1) {
            if (enabled) {
                return HashCombine(HashCombine(stage_hash, cached_salt), cached_th);
            }
            const u64 codegen = ComputeShaderV2CodegenMaskUncached();
            return HashCombine(
                HashCombine(stage_hash, (0x7632000000000000ull | ShaderV2ModuleVersion) ^ codegen),
                ShaderV2TranslatorHash());
        }
    }

    const bool enabled = !bb_env_off("BB_V2_MODULE_KEY_CACHE");
    const u64 codegen = ComputeShaderV2CodegenMaskUncached();
    const u64 salt = (0x7632000000000000ull | ShaderV2ModuleVersion) ^ codegen;
    const u64 th = ShaderV2TranslatorHash();

    if (!st.write_lock.test_and_set(std::memory_order_acquire)) {
        const u64 old_seq = st.seq.load(std::memory_order_relaxed);
        const u64 odd_seq = (old_seq & ~1ull) + 1ull;
        st.seq.store(odd_seq, std::memory_order_release);
        st.epoch.store(cur_epoch, std::memory_order_relaxed);
        st.cache_enabled.store(enabled, std::memory_order_relaxed);
        st.salt.store(salt, std::memory_order_relaxed);
        st.translator_hash.store(th, std::memory_order_relaxed);
        st.seq.store(odd_seq + 1ull, std::memory_order_release);
        st.write_lock.clear(std::memory_order_release);
    }
    return HashCombine(HashCombine(stage_hash, salt), th);
}

#ifndef BINE_TASK1_STANDALONE_TEST

/// Ready metadata persisted alongside a Ready V2 module (`BB_V2_READY_MODULE_CACHE`).
struct V2ReadyMetadata {
    bool ready = false;
    u16 ready_root_mask = 0;
    u16 ready_cpu_root_mask = 0;
    u16 ready_const_only_root_mask = 0;
    std::array<u32, 16> ready_root_bytes{};
    std::vector<ShaderV2::ReadyNestedSrtSpan> ready_nested_srts;
    u16 ready_sharp_ud_mask = 0;
    bool ready_force_degamma = false;
    bool ready_scene_mip_bias = false;
    std::vector<ShaderV2::ReadyResourceSlot> ready_resources;
};

/// A v2 module read from or written to the cache. `key` is ShaderV2ModuleKey's value.
struct V2Module {
    u64 key{};
    /// The program and the draw state the module was translated for. A compute module's own
    /// cache key is HashCombine(pgm_hash, stage_state); its store key is `key`.
    u64 pgm_hash{};
    u64 stage_state{};
    u32 sw_stage = 0;
    std::vector<ShaderV2::DescriptorBinding> descriptors;
    std::vector<u32> spirv;
    ShaderV2::FragmentInterface interp;
    GcnV2::Plan::MotionPlan motion;
    bool table = false; ///< BB_V2_TABLE: the module reads the set-2 rows
    bool uses_flat_ud = false; ///< the module reads the flat user-data record
    /// BB_V2_TABLE_DRAW_ID: the row is the pushed base row plus gl_DrawID (a flat varying in the
    /// fragment stage). A module of the other row-addressing mode must not be reused.
    bool table_draw_id = false;
    u32 elided_tcs_factors = 0;
    bool wave32 = false;
    GcnV2::Plan::UpscaleHints upscale;
    bool ready = false;
    u16 ready_root_mask = 0;
    u16 ready_cpu_root_mask = 0;
    u16 ready_const_only_root_mask = 0;
    std::array<u32, 16> ready_root_bytes{};
    std::vector<ShaderV2::ReadyNestedSrtSpan> ready_nested_srts;
    u16 ready_sharp_ud_mask = 0;
    bool ready_force_degamma = false;
    bool ready_scene_mip_bias = false;
    std::vector<ShaderV2::ReadyResourceSlot> ready_resources;
};

/// The shader binary version this process writes and accepts (BB_SHADER_OPT picks one).
[[nodiscard]] u32 CurrentShaderBinaryVersion();

/// The synthetic object-motion target of a graphics key: the attachment bit and count, the gap
/// formats, and the R32G32_UINT target 7 with its write mask and one sample. The single place
/// both key builders (PipelineCache::RefreshGraphicsKey and ReadyKeyShadow::Build) fill it, so a
/// recorded motion draw finds the pipeline stage B compiled (the lookup is a byte compare).
void FillMotionTarget(GraphicsPipelineKey& key);

void SaveCompute(const ComputePipelineKey& key, const ComputePipeline::SerializationSupport& sdata);
void SaveGraphics(const GraphicsPipelineKey& key, u64 hash,
                  const GraphicsPipeline::SerializationSupport& sdata);
void SaveShaderMeta(const Shader::Info& info, const Shader::StageSpecialization& spec,
                    u64 perm_hash, size_t perm_idx);
/// The persistent prefix of a stage's Info (Shader::Info::Serialize): a v2 compute pipeline
/// stores it with its key so a later start can recreate the pipeline without the old metadata.
[[nodiscard]] std::vector<u8> SerializeShaderInfo(const Shader::Info& info);
void SaveShaderBinary(std::vector<u32>&& spv, u64 pgm_hash, size_t perm_idx);
/// The inputs of a permutation's compilation (shader_capture.h TakeInput).
void SaveShaderInput(std::vector<u8>&& input, u64 pgm_hash, size_t perm_idx);

/// BB_SHADER_V2=on: a module the v2 translator generated, keyed by ShaderV2ModuleKey of the
/// stage hash the selection used (pipeline_compile.cpp CompileV2Module).
void SaveShaderV2Module(const Shader::Info& info, u32 sw_stage, u64 stage_state,
                        std::vector<u32>&& spirv,
                        const std::vector<ShaderV2::DescriptorBinding>& descriptors,
                        const ShaderV2::FragmentInterface& interp,
                        const GcnV2::Plan::MotionPlan& motion, bool table = false,
                        bool uses_flat_ud = false,
                        const GcnV2::Plan::UpscaleHints& upscale = {},
                        bool table_draw_id = false,
                        u32 elided_tcs_factors = 0,
                        bool wave32 = false,
                        const V2ReadyMetadata* ready_meta = nullptr);
/// Reads one cache entry (WarmUp). False: another module version (the modules are translated
/// again); a damaged entry throws Serialization::CorruptData and the cache is rebuilt.
[[nodiscard]] bool ParseShaderV2Module(std::vector<u8>&& data, V2Module& module);

/// The bytes of a module's cache entry (pipeline_store_v2.cpp). SaveShaderV2Module stores them
/// in BlobStore; shader_rebuild.cpp writes `<key>.v2` for a record without the game.
[[nodiscard]] std::vector<u8> SerializeShaderV2Module(
    const Shader::Info& info, u32 sw_stage, u64 stage_state, const std::vector<u32>& spirv,
    const std::vector<ShaderV2::DescriptorBinding>& descriptors,
    const ShaderV2::FragmentInterface& interp, const GcnV2::Plan::MotionPlan& motion, bool table,
    bool uses_flat_ud, const GcnV2::Plan::UpscaleHints& upscale, bool table_draw_id = false,
    u32 elided_tcs_factors = 0, bool wave32 = false,
    const V2ReadyMetadata* ready_meta = nullptr);

#endif // BINE_TASK1_STANDALONE_TEST

} // namespace Vulkan::PipelineStore
