// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// BB_GAME_VK_DIRECT: the lock-free names the game threads and the GPU thread share. A pipeline
// the GPU thread has already selected and created is published here once, keyed by its two
// program addresses plus the register state baked into it; the game's GX threads read an entry
// without a lock while the GPU thread publishes the next ones. A second, coarser table remembers
// which (vs, ps) pair is unambiguous when a worker's DCB slice never wrote the render-target
// registers, and a seqlock carries the current Set 1/Set 2, tables and push layout.
#pragma once

#include <atomic>
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "common/types.h"
#include "gcn/sharps.h"
#include "render/game_vk_state.h"
#include "render/pipeline_rendering_formats.h"
#include "vulkan/vk_common.h"

namespace Vulkan {

class GraphicsPipeline;

namespace GameVkDirect {

inline constexpr u32 kDirectorySlots = 8192;
inline constexpr u32 kTemplateSlots = 1024;
/// A (vs, ps) pair usually has a handful of fixed-function variants (formats, blend, topology)
/// and, for an uber-shader, several fetch shaders. The template table keeps them all so a sliced
/// DCB can pick by the words its slice wrote and by the fetch address its user data names.
inline constexpr u32 kMaxTemplateVariants = 64;
/// plan ids are 0-based: an entry without one must not be mistaken for plan 0.
inline constexpr u32 kInvalidPlanId = ~0u;
/// The guest virtual address mask of a fetch shader pointer (48-bit, like the old path's reads).
inline constexpr u64 kFetchAddressMask = 0xFFFFFFFFFFFFull;

/// One fetch-shader attribute the D1 witness resolves from a draw's user data: the fields
/// VertexAttribute::GetSharp uses for the V# (the table pointer SGPR pair, the V#'s dword offset
/// in that table and the typed-format override).
struct WitnessAttribute {
    u8 sgpr_base = 0;
    u8 dword_offset = 0;
    u8 data_format = 0;
    u8 num_format = 0;
    u8 inst_offset = 0;
    u8 semantic = 0;
    u8 instance_data = 0;
};

/// One format-bearing V# of a program's v2 plan, as the draw's user data resolves it: the same
/// source words ShaderV2::MakeDescriptor stores. Word 3 (dst_sel/num_format/data_format/type)
/// is the part the module's decode depends on, so the witness hashes it.
struct WitnessBuffer {
    u8 kind = 0; ///< ShaderV2::DescriptorKind
    u8 dwords = 0;
    u16 usage = 0; ///< GcnV2::Plan::ResourceUsage bits
    u8 table_mask = 0;
    bool contiguous_table = false; ///< All dwords read contiguously from source[0] + table_offset[0]
    std::array<u32, 8> source{};
    std::array<u32, 8> table_offset{};
    std::array<u32, 8> immediate{};
};

/// One sampled image or sampler of a program's v2 plan, as the recording thread needs it: the
/// binding's dword sources, the module's compile-time specialization, and (for samplers) the
/// S# edits the module bakes in. The recording thread resolves the draw's own T#/S# and derives
/// the live spec key; a draw whose module specialization differs is drawn by the old path.
struct WitnessResource {
    u8 kind = 0; ///< ShaderV2::DescriptorKind
    u8 dwords = 0;
    u16 usage = 0; ///< GcnV2::Plan::ResourceUsage bits
    u32 sampler_edits = 0;
    u8 table_mask = 0;
    u8 bindless_kind = 0;
    u8 ordinal = 255;
    bool force_degamma = false;
    bool apply_scene_mip_bias = false;
    bool contiguous_table = false; ///< All dwords read contiguously from source[0] + table_offset[0]
    u32 expected_spec_key = 0; ///< ReadyImageSpecKey / ReadySamplerSpecKey of the module
    std::array<u32, 8> source{};
    std::array<u32, 8> table_offset{};
    std::array<u32, 8> immediate{};
};

/// The format-bearing part of one shader program, published once by the GPU thread: the v2
/// plan's formatted buffer V#s (BUFFER_*_FORMAT_* lowers to code chosen by the draw's V#) and
/// the sampled images/samplers the module specialized for. A recording thread resolves them
/// from its own draw's user data and hashes (or compares) the words/keys.
struct ProgramWitness {
    std::vector<WitnessBuffer> formatted_buffers;
    /// Every StorageBuffer V# of the plan (formatted or not). The recording thread resolves the
    /// draw's own sharp for each and applies PipelineCache::MotionWanted's rule: a stride-16
    /// buffer whose size names a palette makes the draw's pipeline the motion variant. The same
    /// list tells a static world piece (no Skeleton buffer) from a character.
    std::vector<WitnessBuffer> storage_buffers;
    /// The vertex program's v2 motion plan says a world matrix per instance can move the draw:
    /// D1 records only the gated static class (motion_param 0) and leaves instanced history to
    /// the ordinary path.
    bool motion_instance_matrix = false;
    bool has_storage_image = false;
    /// Every bindless sampled image and sampler of the plan with the compilation's expected
    /// spec key: D1 must register the draw's own T#/S# and only record a draw whose live spec
    /// key matches the one the module was compiled for.
    std::vector<WitnessResource> ready_resources;
    /// Precomputed UserData slot mask (0..15) and external SRT table spans read by
    /// `ready_resources` for O(1) per-thread material resource caching (`BB_GAME_VK_MAT_RES_CACHE`).
    u16 ready_res_ud_mask = 0;
    u8 ready_res_table_root_count = 0;
    bool ready_res_cacheable = true;
    std::array<u8, 4> ready_res_table_roots{};
    std::array<u32, 4> ready_res_table_min_off{};
    std::array<u32, 4> ready_res_table_end_off{};
    /// False when the program's formats could not be named (a stage without a v2 plan, a
    /// bindless resource without a compile-time spec key): an entry that cannot witness them is
    /// published ineligible instead of aliasing another format/specialization.
    bool valid = false;
};

/// What a published pipeline names; immutable after publication.
struct PublishedPipeline {
    vk::Pipeline handle{};
    /// The pipeline the drawing thread selected for this entry (the inline, hardware-fetch form);
    /// the verify walk compares its own selection with this handle. Zero or equal to `handle`
    /// when the entry is the drawn pipeline itself.
    vk::Pipeline source_handle{};
    const GraphicsPipeline* pipeline = nullptr;
    u32 plan_id = kInvalidPlanId;
    bool multistage = false;
    bool eligible = false; ///< no fixed-function vertex bindings (or hw_vertex_input), single-stage Ready
    bool hw_vertex_input = false; ///< BB_GAME_VK_DIRECT_HW_VFETCH: non-pulled VS with dynamic vertex input
    /// Why `eligible` is false (0 for an eligible entry): 1 formats, 2 no plan, 4 a
    /// fixed-function vertex input, 8 a Ready pipeline that does not pull its attributes,
    /// 16 a motion-vector pipeline without a format witness (its V#s cannot name the static
    /// class; BB_GAME_VK_DIRECT_WITNESS=0), 32 a format witness that could not be read (or a
    /// stage without a v2 plan).
    u8 ineligible_flags = 0;
    PipelineRenderingFormats formats{};
    u64 formats_hash = 0;
    u64 static_regs_hash = 0; ///< HashGamePipelineStaticState (includes the formats)
    u64 plain_static_hash = 0; ///< HashGamePipelineStaticStateNoFormats (the template key)
    u64 inherited_state_hash = 0;
    u64 dynamic_base_hash = 0;
    u32 prim_topology = 0;
    u8 vgt_shader_stages_en = 0;
    u64 vs_pgm_addr = 0;
    u64 ps_pgm_addr = 0;
    u64 hs_pgm_addr = 0; ///< SwStage::TessellationControl (0 when absent)
    u64 ds_pgm_addr = 0; ///< SwStage::TessellationEval (0 when absent)
    u64 gs_pgm_addr = 0; ///< SwStage::Geometry (0 when absent)
    /// The vertex fetch shader this variant was selected for: the 48-bit guest address its
    /// pipeline baked into the pulled vertex module (0 for a pair without a fetch shader). The
    /// same (vs, ps) and fixed-function state is used with several uber-shader fetch layouts, so
    /// this must be part of the exact key and of a sliced DCB's candidate match.
    u64 fetch_addr = 0;
    /// The VS user-data SGPR pair that held `fetch_addr` (from Shader::Info; -1: none). Recorded
    /// for diagnostics and for the per-program table the game threads read.
    s32 fetch_sgpr_base = -1;
    /// The fetch shader's base-vertex/base-instance user-data SGPRs (-1: the fetch shader adds
    /// none). The ordinary path passes these as the draw call's firstVertex/firstInstance
    /// (GetDrawOffsets); the v2 vertex module replaces them with BaseVertex/BaseInstance, so a D1
    /// draw must carry them or a Ready UI/Scaleform draw reads the wrong vertices.
    s32 fetch_vertex_offset_sgpr = -1;
    s32 fetch_instance_offset_sgpr = -1;
    /// The fetch shader's static layout (attribute list, typed formats) as one hash. The per-draw
    /// part of the witness is each attribute's V# word 3, which the recording thread resolves
    /// from its own draw's user data.
    u64 fetch_spec_hash = 0;
    std::vector<WitnessAttribute> fetch_attributes;
    /// The format witness of the draw this entry was published for: the fetch attributes' V#
    /// word 3 plus the two programs' formatted V# word 3, hashed. Two draws of one exact key
    /// with another format cannot share the entry (BB_GAME_VK_DIRECT_WITNESS).
    u64 witness = 0;
    bool witness_valid = false;
    /// Module compile-time expected_spec_key per ready_resources entry (in ProgramWitness order),
    /// because ProgramWitness is published once per pgm_addr while different specializations of
    /// the same program pair can bake different T#/S# spec keys.
    std::vector<u32> vs_ready_spec_keys;
    std::vector<u32> ps_ready_spec_keys;
    /// The pipeline writes motion vectors (GraphicsPipelineKey::motion_vectors). The directory
    /// key carries the bit, and the recording thread admits only the gated static class: no
    /// Skeleton V# and no per-instance world matrix, for which the ordinary path also uses the
    /// constant motion_param 0. A moving character or instanced draw falls back to the ordinary
    /// path, which supplies the draw's own history slot.
    bool motion_vectors = false;
    bool scene_mip_bias = false;
    bool is_indirect = false;
    u16 indirect_vertex_sgpr = 0;
    u16 indirect_instance_sgpr = 0;
    /// The registers the pipeline's static state and a secondary's dynamic state were derived
    /// from; a sliced DCB seeds its shadow from this.
    PipelineRegSnapshot snapshot{};
    /// The colour write masks the pipeline was compiled with (the dynamic state its layout
    /// carries); the recorder emits them with the rest of the dynamic state.
    std::array<vk::ColorComponentFlags, Gcn::NUM_COLOR_BUFFERS> write_masks{};
    /// Draws this variant served since publication (and the increments of HasStableEntry):
    /// Path B breaks equal scores by it, and the adaptive refresh compares it with the
    /// dominant mismatch's draw count. Mutable: readers update it through a const pointer.
    mutable std::atomic<u64> use_hits{0};
    /// BB_GAME_VK_DIRECT_HW_VFETCH_TWIN: set when a span using this pipeline's HW vertex buffers
    /// was rejected for in_place_gpu_modified. Once `twin_ready` is published, RecordDraw switches
    /// this pipeline to its pulled CatalogTwin (which reads VBs via BDA/table, not in-place).
    mutable std::atomic<bool> gpu_vb_rejected{false};
    mutable std::atomic<bool> vfetch_rejected{false};
    mutable std::atomic<bool> twin_unavailable{false};
    mutable std::atomic<bool> twin_ready{false};
    mutable const GraphicsPipeline* twin_pipeline = nullptr;
    mutable vk::Pipeline twin_handle{};
    mutable u32 twin_plan_id = kInvalidPlanId;
};

/// Set 1/Set 2, table epoch and push layout read by a recording thread. Written whole by the
/// GPU thread under a seqlock; readers retry, never block.
struct PassEnv {
    vk::PipelineLayout ready_layout{};
    vk::DescriptorSet bindless_set{};
    vk::DescriptorSet ready_set{};
    u32 table_epoch = 0;
    u32 table_masks = 0;
    u64 zero_bda = 0;
    u64 single_rows_base = 0;
    u32 page_shift = 0;
    u32 scene_size = 0;
    u32 ui_motion_param = 0; ///< UiComposition::EdgeParam of the open pass (0: none)
    float target_scale[2] = {1.0f, 1.0f};
    bool jitter_zero = true;
    /// BB_V2_JITTER_SHADER: this draw is a scene pass draw whose v2 vertex shader applies the
    /// sub-pixel jitter from the pass's BDA buffer. A direct span carries the flag so the GPU
    /// thread writes the right buffer value when it opens the span's pass.
    bool jitter_scene = false;
    /// BB_V2_JITTER_SHADER: the NDC shift the pass's BDA buffer held when this draw was recorded.
    /// The buffer is per pass, not per draw; a direct span that opens its own pass writes the
    /// value before its draws run, and a span that wants to join an open pass may only do so when
    /// the value matches what that pass holds.
    float jitter_ndc[2] = {0.0f, 0.0f};
    /// BB_V2_READY_MIP_BIAS: the temporal upscaler's scene LOD bias is active. A D1-recorded
    /// Ready draw must match RecordAllowed's rule: with the bias active only a module that bakes
    /// it (and has no vertex-ready resources) may run, and without it a baking module may not.
    bool scene_mip_bias_active = false;
    /// BB_V2_JITTER_SHADER: BbStats::gpu_frames when the environment was published. The jitter
    /// buffer holds the frame's phase, so a direct span recorded against a value from another
    /// frame must not write it into the pass (see RecordDraw); the inline path republishes.
    u64 frame = 0;
    /// Explicit padding: PublishPassEnv compares the whole struct word by word, so every byte
    /// must have a defined value.
    u8 reserved[1]{};
    u64 invalidation_epoch = 0;
    u64 ui_color_addr = 0;
    u64 ui_depth_addr = 0;
    u32 ui_guest_width = 0;
    u32 ui_guest_height = 0;
    u32 ui_output_width = 0;
    u32 ui_output_height = 0;
    u32 ui_native_ui = 0;
    u32 ui_phase_active = 0;
    u64 ui_trigger_vs = 0;
    u32 ui_scaled_session = 0;
    u32 configured_scene_size = 0;
    float configured_scene_scale[2] = {1.0f, 1.0f};
    u8 active_clip_space = 0;
    u8 clip_space_pad[3]{};
    u32 env_tail_pad = 0;
    DynamicDeviceCaps caps{};
};

void Initialize() noexcept;
void Shutdown() noexcept;

/// GPU thread: publishes the pass environment (once per change).
void PublishPassEnv(const PassEnv& env) noexcept;
/// Any thread: copies the current environment; false when none was published yet.
[[nodiscard]] bool ReadPassEnv(PassEnv& out) noexcept;
/// Any thread (BB_PASS_ENV_CACHE=1): checks seqlock version first and skips copying PassEnv when
/// unchanged since `cached_seq`.
[[nodiscard]] bool ReadPassEnvCached(u64& cached_seq, PassEnv& cached_env) noexcept;

/// GPU thread: adds an entry (a repeat of the same key is ignored). The template table learns
/// the (vs, ps) pair and its ambiguity from every publication, eligible or not.
void PublishPipeline(std::unique_ptr<PublishedPipeline> entry);
/// GPU thread: the vertex program's fetch-shader user-data pair (Shader::Info's
/// fetch_shader_sgpr_base), so a recording thread can read the live fetch address from the
/// draw's own user data without touching the shader cache. -1: no fetch shader.
void PublishProgramFetch(u64 vs_pgm_addr, s32 fetch_sgpr_base) noexcept;
/// Any thread: the fetch-shader user-data pair of a vertex program; -1 when unknown.
[[nodiscard]] s32 FindProgramFetch(u64 vs_pgm_addr) noexcept;
/// Fetch-shader attribute layout published once per fetch_addr, so Path A can compute a draw's
/// V# witness before looking up the directory entry.
struct FetchWitness {
    u64 fetch_spec_hash = 0;
    std::vector<WitnessAttribute> attributes;
    bool valid = false;
};

/// GPU thread: publishes a fetch shader's attribute layout (first publication wins).
void PublishFetchWitness(u64 fetch_addr, FetchWitness witness) noexcept;
/// Any thread: a fetch shader's attribute layout; null when not published yet.
[[nodiscard]] const FetchWitness* FindFetchWitness(u64 fetch_addr) noexcept;
/// Whether BB_GAME_VK_DIRECT_WITNESS_KEY is enabled (witness included in KeyHash/EntrySlot).
[[nodiscard]] bool WitnessKeyEnabled() noexcept;
/// Unit-test override for WitnessKeyEnabled(): -1 restores env, 0 off, 1 on.
void SetWitnessKeyForTest(int state) noexcept;
/// Whether BB_GAME_VK_DIRECT_CLIP_SPACE_DUAL is enabled (dual clip_space slots per EntrySlot).
[[nodiscard]] bool ClipSpaceDualEnabled() noexcept;
/// Unit-test override for ClipSpaceDualEnabled(): -1 restores env, 0 off, 1 on.
void SetClipSpaceDualForTest(int state) noexcept;

/// GPU thread: the format witness of one shader program. The first publication wins; the plan is
/// a property of the program's code, not of the draw that happened to publish it.
void PublishProgramWitness(u64 pgm_addr, ProgramWitness witness) noexcept;
/// Any thread: a program's format witness; null while the GPU thread has not published it.
[[nodiscard]] const ProgramWitness* FindProgramWitness(u64 pgm_addr) noexcept;
/// Recording threads: a draw's format witness disagreed with its entry (`resolved` false: a V#
/// could not be read, so the draw was not recorded).
void NoteWitnessMiss(bool resolved) noexcept;
/// Exact key lookup. `motion_vectors` is part of the key: the same (vs, ps, static, fetch) is
/// used with and without the motion attachment (the vertex V#s decide it at draw time).
/// When BB_GAME_VK_DIRECT_WITNESS_KEY=1, `witness` is also part of the key.
[[nodiscard]] constexpr u64 PackIndirectPipelineKey(bool is_indirect, u16 vertex_sgpr,
                                                     u16 instance_sgpr) noexcept {
    return is_indirect ? (0x80000000ull | (u64(vertex_sgpr) << 16) | u64(instance_sgpr)) : 0ull;
}

[[nodiscard]] const PublishedPipeline* FindPipeline(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                                    u64 static_regs_hash, u64 fetch_addr,
                                                    bool motion_vectors = false, u64 hs_pgm_addr = 0,
                                                    u64 ds_pgm_addr = 0, u64 gs_pgm_addr = 0,
                                                    u64 witness = 0, u64 indirect_key = 0,
                                                    int preferred_clip_space = -1) noexcept;
[[nodiscard]] bool HasStableEntry(u64 vs_pgm_addr, u64 ps_pgm_addr, u64 static_regs_hash,
                                  u64 fetch_addr, u64 dynamic_base_hash, bool motion_vectors = false,
                                  u64 hs_pgm_addr = 0, u64 ds_pgm_addr = 0, u64 gs_pgm_addr = 0,
                                  u64 witness = 0, u64 indirect_key = 0) noexcept;
/// The unique (vs, ps) template whose non-format static state agrees with `plain_static_hash`;
/// null when the pair never appeared, is ambiguous, or its state differs.
[[nodiscard]] const PublishedPipeline* FindTemplate(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                                    u64 plain_static_hash,
                                                    u64 hs_pgm_addr = 0,
                                                    u64 ds_pgm_addr = 0,
                                                    u64 gs_pgm_addr = 0) noexcept;
/// True when the `(vs, ps, hs, ds, gs)` template slot has exactly one published eligible variant
/// matching `expected` (not ambiguous, not overflowed). Any subsequent publication for the pair
/// bumps `DirectoryGeneration()`, invalidating callers that cached this fact at an earlier gen.
[[nodiscard]] bool IsTemplateUnambiguous(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                         const PublishedPipeline* expected,
                                         u64 hs_pgm_addr = 0, u64 ds_pgm_addr = 0,
                                         u64 gs_pgm_addr = 0) noexcept;
/// True when all published pipelines for `(vs, ps, hs, ds, gs)` share the same material/format
/// specialization signature (witness, motion_vectors, and Ready T#/S# spec keys), even if the
/// shader pair appears in multiple render passes or static fixed-function states. Guarded by
/// `DirectoryGeneration()`: any new publication with a different signature sets
/// `has_material_variants = 1` and bumps `DirectoryGeneration()`.
[[nodiscard]] bool IsMaterialIndependent(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                         u64 hs_pgm_addr = 0, u64 ds_pgm_addr = 0,
                                         u64 gs_pgm_addr = 0) noexcept;
/// Every distinct variant published for a (vs, ps) pair (at most kMaxTemplateVariants); 0 when
/// the pair is unknown or overflowed. A sliced DCB filters them by the static words it wrote.
[[nodiscard]] u32 FindCandidates(
    u64 vs_pgm_addr, u64 ps_pgm_addr,
    std::array<const PublishedPipeline*, kMaxTemplateVariants>& out,
    u64 hs_pgm_addr = 0, u64 ds_pgm_addr = 0, u64 gs_pgm_addr = 0) noexcept;

/// Records `draws` draws served by `entry` (and its directory slot) so Path B can prefer the
/// dominant variant and the adaptive refresh can compare hits with mismatches. Lock-free.
void NoteDynamicHit(const PublishedPipeline& entry, u32 draws) noexcept;
/// Records `draws` draws whose live dynamic state differs from `entry`'s snapshot; when one
/// mismatch hash dominates the entry's hits, republishes the entry with `live_regs`' snapshot
/// (bounded by kMajorityRefreshLimit). GPU thread.
void NoteDynamicMismatch(const PublishedPipeline& entry, const Gcn::Regs& live_regs,
                         u64 live_dynamic_hash, u32 draws) noexcept;

/// Statistics.
struct DirectoryCounters {
    u64 published = 0;
    u64 templates = 0;
    u64 ambiguous = 0;
    u64 full = 0;
    /// Template entries that hit kMaxTemplateVariants: FindCandidates answers 0 for them, so a
    /// draw of such a (vs, ps) pair can never be recorded however often it is drawn.
    u64 template_overflowed = 0;
    /// Draws whose live format witness did not match the entry (another V# format: the old path
    /// draws them until its own publication reaches the directory), and draws whose V# could not
    /// be resolved at all (the entry is not used).
    u64 witness_miss = 0;
    u64 witness_unresolved = 0;
};
[[nodiscard]] DirectoryCounters GetDirectoryCounters() noexcept;

/// What the template table knows about a (vs, ps) pair (BB_GAME_VK_DIRECT_REPORT diagnostics).
enum class TemplatePair : u8 {
    Unknown,   ///< no publication of the pair
    Known,     ///< variants are selectable
    Ambiguous, ///< several static variants (still selectable)
    Overflowed ///< kMaxTemplateVariants reached: FindCandidates refuses the pair
};
[[nodiscard]] TemplatePair LookupTemplatePair(u64 vs_pgm_addr, u64 ps_pgm_addr,
                                              u32& variants, u64 hs_pgm_addr = 0,
                                              u64 ds_pgm_addr = 0,
                                              u64 gs_pgm_addr = 0) noexcept;
/// Bumped whenever a publication changes what FindPipeline/FindCandidates answer (a new entry, an
/// upgraded or refreshed variant, a new template candidate, ambiguity or overflow). A caller that
/// caches a chosen variant across draws compares it instead of assuming the answer is immutable.
[[nodiscard]] u64 DirectoryGeneration() noexcept;

inline constexpr u32 kMaxHwVertexAttributes = 32;
inline constexpr u64 kMaxHwVertexBufferBytes = 256ull << 20;

struct HwVertexInputDesc {
    std::array<vk::VertexInputBindingDescription2EXT, kMaxHwVertexAttributes> bindings{};
    std::array<vk::VertexInputAttributeDescription2EXT, kMaxHwVertexAttributes> attrs{};
    std::array<u64, kMaxHwVertexAttributes> vas{};
    std::array<u64, kMaxHwVertexAttributes> sizes{};
    u32 count = 0;
};

/// Builds VK_EXT_vertex_input_dynamic_state descriptions and guest VA/size ranges from the
/// published fetch attributes and live V#s. Returns false when any attribute has an unsupported
/// format, exceeds `max_vertex_stride`, uses an unsupported zero instance divisor, exceeds the
/// 256 MiB per-binding limit, or wraps the 64-bit address space.
[[nodiscard]] bool BuildHwVertexInput(std::span<const WitnessAttribute> attributes,
                                      std::span<const Gcn::Buffer> sharps, u32 rate0, u32 rate1,
                                      u32 max_vertex_stride, HwVertexInputDesc& out) noexcept;

} // namespace GameVkDirect
} // namespace Vulkan
