// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: Rasterizer, the draw and dispatch entry points: pipeline selection, then recording here or on the
// draw recording thread (raster_pipe.cpp), and the per-frame bookkeeping.

#include <mutex>
#include <optional>
#include "shim/bb_env.h"
#include <set>
#include <string>
#include <filesystem>
#include "render/raster_internal.h"
#include "render/bindless.h"
#include "memory/writer_census.h"
#include "render/shader_v2.h"
#include "render/v2_set_skip.h"
#include "render/v2_table.h"
#include "render/v2_series.h"
#include "render/shader_v2_real_verify.h"
#include "render/shader_v2_verify.h"
#include "render/pass_mt.h"
#include "upscale/inf_display_fsr1.h"
#include <vk_mem_alloc.h>

namespace Vulkan {

Rasterizer::Rasterizer(const Instance& instance_, Scheduler& scheduler_, Runtime& runtime_,
                       BbCp::CommandProcessor* liverpool_)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_}, page_watch{this},
      buffer_cache{instance, scheduler, runtime, liverpool_, texture_cache, page_watch},
      texture_cache{instance, scheduler, runtime, liverpool_, buffer_cache, page_watch},
      liverpool{liverpool_}, memory{Core::Memory::Instance()},
      pipeline_cache{instance, scheduler, liverpool, buffer_cache.GetSparsePageShift()},
      host_markers_enabled{EmulatorSettings.IsVkHostMarkersEnabled()},
      guest_markers_enabled{EmulatorSettings.IsVkGuestMarkersEnabled()} {
    // BB_V2_BINDLESS: the set-1 arrays exist before the first v2 module is compiled (the
    // selection asks Bindless::Available()).
    if (Bindless::Requested()) {
        Bindless::Initialize(instance);
    }
    // BB_V2_TABLE: the set-2 row buffer exists before the first v2 module is compiled.
    if (V2Table::Requested()) {
        V2Table::Initialize(instance, buffer_cache);
    }
    // BB_SHADER_V2=verify: the scratch targets and the per-program comparison (raster_verify.cpp).
    if (ShaderV2::Verify()) {
        v2_verify = std::make_unique<ShaderV2::Verifier>(instance, scheduler);
        std::printf("V2 verify: BB_SHADER_V2=verify, every v2 draw is drawn again by the old "
                    "pipeline and compared on the host\n");
    }
    // BB_SHADER_V2=verify2: the real pass copied and compared per program (raster_verify_real.cpp).
    if (ShaderV2::Verify2()) {
        v2_real_verify = std::make_unique<ShaderV2::RealVerifier>(instance, scheduler, runtime);
        std::printf("V2 verify2: BB_SHADER_V2=verify2, every v2 draw is run once with the v2 "
                    "modules and once with the old pipeline into the real targets; the old result "
                    "stays in the frame%s\n",
                    v2_real_verify->All() ? " (every draw; VERIFY2_ALL=1)" : "");
    }
    // Before the rasterizer is bound: Liverpool enqueues buffers only once it sees it.
    draw_prep = std::make_unique<DrawPreparation>(pipeline_cache);
    // A program (or fetch shader) that does not look like one yet: the game may have copied it
    // into place with the GPU (DMA) in work recorded but not run yet (another game: all-zero
    // programs, the load hung). Called on the GPU command thread, inside a draw: the work
    // handed to the recording thread and recorded before it runs, so a
    // program the GPU copies into place (in place in guest memory) is there. No read back of
    // GPU-modified ranges here: downloading 512 KiB windows at draws overwrote what the CPU had
    // written there with older GPU data (another game: shader code zeroed, characters missing,
    // 5 FPS), and asking this very thread for one waited forever.
    pipeline_cache.SetProgramWriteSync(
        [this](VAddr address, u64 size) { SyncProgramWrites(address, size); });
    pipeline_cache.SetProgramMemorySync([this](VAddr, u64) {
        DrainDrawPipe(); // a copy into place may still be a packet for the recording thread
        Finish();
    });
    scene_targets = std::make_unique<SceneTargets>(instance, scheduler, runtime, texture_cache);
    // Object motion first: it fixes the buffer addresses the motion shader variants embed.
    object_motion = std::make_unique<ObjectMotion>(instance, scheduler);
    pipeline_cache.Preload();
    camera_motion = std::make_unique<CameraMotion>(instance, scheduler, texture_cache, runtime);
    camera_motion->SetObjectMotion(object_motion.get());
    upscaler = std::make_unique<TemporalUpscaler>(instance, scheduler, texture_cache, runtime,
                                                  *camera_motion, *scene_targets);
    inf_taa_fsr = std::make_unique<InfTaaFsr>(instance, scheduler, texture_cache, runtime);
    inf_display_fsr1 =
        std::make_unique<InfDisplayFsr1>(instance, scheduler, texture_cache, runtime);
    upscaler->display_override = [this](VAddr address, TemporalUpscaler::Display& display) {
        return InfDisplayOverride(address, display);
    };
    vbao = std::make_unique<Vbao>(instance, scheduler, texture_cache, runtime, *camera_motion);
    upscaler->on_upscaled = [this](vk::Image output, u32 width, u32 height) {
        vbao->OnUpscaled(output, width, height);
    };
    prompts = std::make_unique<ButtonPrompts>(instance, scheduler, buffer_cache);
    if (!EmulatorSettings.IsNullGPU()) {
        liverpool->BindRasterizer(this);
    }
    BbGuestMemory::Install(instance); // bbport: before the runtime maps direct memory
    memory->SetRasterizer(this);

    GpuProfiler::Init(instance, scheduler);
    if (DrawPipeWanted()) {
        constant_ring = std::make_unique<ConstantRing>(instance, scheduler);
        draw_pipe = std::make_unique<DrawPipe>(&RunDrawPacket, this);
        buffer_cache.in_place_read_context = this;
        buffer_cache.in_place_read_hook = [](void* context, VAddr address, u64 size) {
            auto& self = *static_cast<Rasterizer*>(context);
            if (DrawPipe::OnStageB()) {
                self.gpu_reads.Note(address, size, self.stage_b_packet);
            }
        };
        // BB_RESOLVE_WORKERS=n (stage 2, docs/pipeline_4stage.ru.md): threads that check and copy
        // the constants of draws between the GPU command thread and the recording thread.
        static const u32 resolvers = [] {
            const char* env = bb_env("BB_RESOLVE_WORKERS");
            return env ? u32(std::clamp(std::atoi(env), 0, 4)) : 0u;
        }();
        // Without resolve workers stage A is the only thread noting reads (PendingReads::Raise).
        pending_reads.single_writer = resolvers == 0;
        pending_resolve.single_writer = true;
        // The in-place reads are noted by the stage B hook only (it checks OnStageB), so one
        // thread writes this table too.
        gpu_reads.single_writer = true;
        if (resolvers != 0) {
            for (u32 i = 0; i < resolvers; ++i) {
                worker_rings.push_back(std::make_unique<ConstantRing>(instance, scheduler));
            }
            draw_pipe->StartResolvers(&ResolvePacket, resolvers);
            std::printf("GPU: %u constant resolve workers (BB_RESOLVE_WORKERS)\n", resolvers);
        }
    }
    // bbport: this thread joins the texture binding helper before it changes image state.
    runtime.SetImageAccessHook(&JoinBindHelper, this);
    scheduler.SetSubmitCallback([this](Vulkan::SubmitInfo& info) {
        runtime.FlushBarriers();
        buffer_cache.SubmitPendingArenaBinds(info);
    });
}

Rasterizer::~Rasterizer() = default;

bool Rasterizer::InfDisplayOverride(VAddr address, TemporalUpscaler::Display& display) {
    if (!inf_display_fsr1) {
        return false;
    }
    InfDisplayFsr1::Display image;
    if (!inf_display_fsr1->Override(address, image)) {
        return false;
    }
    // BB_PRESENT_DUMP_TRIGGER: this path bypasses the upscaler's own dump of a scaled frame.
    if (upscaler->PresentDumpDue()) {
        upscaler->DumpPresented(image.image, image.width, image.height, image.format);
    }
    display = {image.image, image.format, image.width, image.height};
    return true;
}

namespace {
// bbport: the pipeline's own type (optional<const ...>): the other one made each draw copy it,
// its attribute list included (a malloc per draw).
std::pair<u32, u32> GetDrawOffsets(
    const Gcn::Regs& regs, const Shader::Info& info,
    const std::optional<const Shader::Gcn::FetchShaderData>& fetch_shader) {
    u32 vertex_offset = regs.index_offset;
    u32 instance_offset = 0;
    if (fetch_shader) {
        if (vertex_offset == 0 && fetch_shader->vertex_offset_sgpr != -1) {
            vertex_offset = info.UserData()[fetch_shader->vertex_offset_sgpr];
        }
        if (fetch_shader->instance_offset_sgpr != -1) {
            instance_offset = info.UserData()[fetch_shader->instance_offset_sgpr];
        }
    }
    return {vertex_offset, instance_offset};
}
} // namespace

void Rasterizer::Draw(bool is_indexed, u32 index_offset, const PreparedDraw* prepared) {
    BB_SECTION(ADraw);
    BbStats::draws.fetch_add(1, std::memory_order_relaxed);

    // bbport: with the draw pipeline this thread only selects the pipeline and hands the draw
    // to the recording thread (DrawRecord there); draws FilterDraw handles itself run here.
    const bool pipelined = UseDrawPipe();
    if (pipelined && !FilterDrawPasses() &&
        !BbToggle::Disabled(BbToggle::PipelinedMemoryWrites)) {
        PostDraw(nullptr, nullptr, false, 0);
        return;
    }
    if (!pipelined || !FilterDrawPasses()) {
        DrainDrawPipe(DrawPipe::ReasonDraw);
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
        if (!FilterDraw()) {
            return;
        }
    }
    const GraphicsPipeline* pipeline = pipeline_cache.GetGraphicsPipeline({}, prepared);
    const PreparedDraw* used_prepared = pipeline_cache.UsedPrepared();
    if (prepared) {
        const u32 state = prepared->state.load(std::memory_order_acquire);
        draw_prep->Count(used_prepared != nullptr,
                         state == PreparedDraw::Pending       ? DrawPreparation::NotReady
                         : state == PreparedDraw::Unavailable ? DrawPreparation::Unavailable
                         : prepared->reg_checksum != liverpool->gfx_reg_checksum
                             ? DrawPreparation::OtherRegisters
                             : DrawPreparation::OtherPrograms);
    }
    if (!pipeline) {
        return;
    }
    if (pipeline->V2Stages() != 0) {
        BbStats::v2_draws.fetch_add(1, std::memory_order_relaxed);
    }
    if (pipelined && FilterDrawPasses()) {
        PostDraw(pipeline, used_prepared, is_indexed, index_offset);
        return;
    }
    DrawRecord(pipeline, used_prepared, is_indexed, index_offset);
}

void Rasterizer::NoteDrawCensus(const GraphicsPipeline* pipeline, const RenderState& state,
                                bool pass_begins, bool is_indexed, u32 first_vertex,
                                u32 first_instance, const DrawBindingContext& ctx) {
    const auto hash = [](const void* data, std::size_t size, u64 seed) {
        return XXH3_64bits_withSeed(data, size, seed);
    };
    DrawCensus::Parts parts;
    const auto* pipe = pipeline;
    parts.pipe = hash(&pipe, sizeof(pipe), hash(&state, sizeof(state), 0));
    for (const auto& info : ctx.image_infos) {
        const std::array<u64, 3> words{u64(VkSampler(info.sampler)), u64(VkImageView(info.imageView)),
                                       u64(info.imageLayout)};
        parts.textures = hash(words.data(), sizeof(words), parts.textures);
    }
    // The constant ring's and the stream buffer's bindings are per-draw copies (constants: their
    // bytes, the first 256); every other buffer a resource the draw reads in place.
    const auto ring_of = [&](vk::Buffer buffer) -> std::span<u8> {
        if (buffer == constant_ring->Handle()) {
            return {constant_ring->Data(0), constant_ring->Data(0) + 1};
        }
        for (const auto& ring : worker_rings) {
            if (buffer == ring->Handle()) {
                return {ring->Data(0), ring->Data(0) + 1};
            }
        }
        if (auto& stream = buffer_cache.GetStreamBuffer(); buffer == stream.Handle()) {
            return stream.mapped_data;
        }
        return {};
    };
    for (const auto& info : ctx.buffer_infos) {
        parts.sizes = hash(&info.range, sizeof(info.range), parts.sizes);
        if (const auto copy = ring_of(info.buffer); !copy.empty()) {
            ++(copy.size() == 1 ? parts.ring_bindings : parts.stream_bindings);
            if (info.range != VK_WHOLE_SIZE && copy.data()) {
                parts.constants =
                    hash(copy.data() + info.offset, std::min<u64>(info.range, 256), parts.constants);
            }
            continue;
        }
        ++parts.buffer_bindings;
        const std::array<u64, 3> words{u64(VkBuffer(info.buffer)), u64(info.offset), u64(info.range)};
        parts.buffers = hash(words.data(), sizeof(words), parts.buffers);
    }
    for (u32 i = 0; i < ctx.vertex_binds.num_buffers; ++i) {
        ++parts.vertex_bindings;
        const std::array<u64, 2> size{u64(ctx.vertex_binds.host_sizes[i]), u64(ctx.vertex_binds.host_strides[i])};
        parts.sizes = hash(size.data(), sizeof(size), parts.sizes);
        const std::array<u64, 2> where{u64(VkBuffer(ctx.vertex_binds.host_buffers[i])),
                                       u64(ctx.vertex_binds.host_offsets[i])};
        parts.vertices = hash(where.data(), sizeof(where), parts.vertices);
    }
    if (is_indexed) {
        parts.sizes = hash(&ctx.index_bind.type, sizeof(ctx.index_bind.type), parts.sizes);
        const std::array<u64, 2> where{u64(VkBuffer(ctx.index_bind.handle)), ctx.index_bind.offset};
        parts.vertices = hash(where.data(), sizeof(where), parts.vertices);
    }
    parts.guest_vertices = ctx.census_guest_vertices ^ (is_indexed ? ctx.census_guest_index * 0x9E3779B97F4A7C15ull : 0);
    const auto& regs = Regs();
    const std::array<u32, 4> counts{regs.num_indices, regs.num_instances.NumInstances(),
                                    first_vertex, first_instance};
    parts.params = hash(counts.data(), sizeof(counts), 0);
    const std::array<float, 4> scale{ctx.push_data.xscale, ctx.push_data.xoffset, ctx.push_data.yscale,
                                     ctx.push_data.yoffset};
    parts.params = hash(scale.data(), sizeof(scale), parts.params);
    const auto& dynamic = scheduler.GetDynamicState();
    const auto& viewports = dynamic.CurrentViewports();
    const auto& scissors = dynamic.CurrentScissors();
    parts.params = hash(viewports.data(), viewports.size() * sizeof(viewports[0]), parts.params);
    parts.params = hash(scissors.data(), scissors.size() * sizeof(scissors[0]), parts.params);
    parts.constants = hash(ctx.push_data.ud_regs.data(), sizeof(ctx.push_data.ud_regs), parts.constants);
    parts.constants =
        hash(ctx.push_data.buf_offsets.data(), sizeof(ctx.push_data.buf_offsets), parts.constants);
    DrawCensus::Note(parts, pass_begins,
                     BbStats::gpu_frames.load(std::memory_order_relaxed));
}

void Rasterizer::NoteV2SeriesCensus(const GraphicsPipeline* pipeline, bool pass_begins,
                                    const DrawBindingContext& ctx) {
    const auto hash = [](const void* data, std::size_t size, u64 seed) {
        return XXH3_64bits_withSeed(data, size, seed);
    };
    V2Series::Draw draw;
    draw.table = pipeline->UsesTable();
    if (!draw.table) {
        V2Series::Note(draw, BbStats::gpu_frames.load(std::memory_order_relaxed));
        return;
    }
    draw.pass_begins = pass_begins;
    draw.barrier = ctx.needs_barrier;
    draw.pipeline = u64(VkPipeline(pipeline->Handle()));
    draw.dynamic = scheduler.GetDynamicState().SeriesKey();
    // The descriptor set: writes by binding, images by view/sampler/layout, buffers by content
    // when they are the CPU-written rings (a per-draw copy of identical bytes is one state) and
    // by handle/offset/range otherwise.
    u64 descriptors = 0;
    const auto buffer_key = [&](const vk::DescriptorBufferInfo& info) -> u64 {
        u8* base = nullptr;
        u64 available = ~0ull;
        if (info.buffer == constant_ring->Handle()) {
            base = constant_ring->Data(0);
        } else {
            for (const auto& ring : worker_rings) {
                if (info.buffer == ring->Handle()) {
                    base = ring->Data(0);
                    break;
                }
            }
            if (base == nullptr) {
                if (auto& stream = buffer_cache.GetStreamBuffer(); info.buffer == stream.Handle()) {
                    base = stream.mapped_data.data();
                    available = stream.mapped_data.size();
                }
            }
        }
        if (base != nullptr && info.range != VK_WHOLE_SIZE && info.range <= 4096 &&
            info.offset + info.range <= available) {
            return hash(base + info.offset, size_t(info.range), 0x5171E5ull);
        }
        if (base != nullptr) {
            draw.oversized = true;
        }
        const std::array<u64, 3> where{u64(VkBuffer(info.buffer)), u64(info.offset),
                                       u64(info.range)};
        return hash(where.data(), sizeof(where), 0xB0FFE4ull);
    };
    const u64 write_count = ctx.set_writes.size();
    descriptors = hash(&write_count, sizeof(write_count), descriptors);
    for (const auto& write : ctx.set_writes) {
        const std::array<u64, 4> fields{u64(write.dstBinding), u64(write.dstArrayElement),
                                        u64(write.descriptorCount),
                                        static_cast<u64>(write.descriptorType)};
        descriptors = hash(fields.data(), sizeof(fields), descriptors);
        for (u32 i = 0; i < write.descriptorCount; ++i) {
            if (write.pImageInfo) {
                const auto& image = write.pImageInfo[i];
                const std::array<u64, 3> words{u64(VkSampler(image.sampler)),
                                               u64(VkImageView(image.imageView)),
                                               u64(image.imageLayout)};
                descriptors = hash(words.data(), sizeof(words), descriptors);
            }
            if (write.pBufferInfo) {
                const u64 key = buffer_key(write.pBufferInfo[i]);
                descriptors = hash(&key, sizeof(key), descriptors);
            }
        }
    }
    descriptors = hash(&ctx.sampler_lod_bias, sizeof(ctx.sampler_lod_bias), descriptors);
    draw.descriptors = descriptors;
    u64 vertices = 0;
    const std::array<u64, 1> vertex_count{u64(ctx.vertex_binds.num_buffers)};
    vertices = hash(vertex_count.data(), sizeof(vertex_count), vertices);
    for (u32 i = 0; i < ctx.vertex_binds.num_buffers; ++i) {
        const std::array<u64, 4> where{
            u64(VkBuffer(ctx.vertex_binds.host_buffers[i])),
            u64(ctx.vertex_binds.host_offsets[i]),
            u64(ctx.vertex_binds.host_sizes[i]),
            u64(ctx.vertex_binds.host_strides[i]),
        };
        vertices = hash(where.data(), sizeof(where), vertices);
    }
    draw.vertices = vertices;
    const std::array<u64, 3> index{u64(VkBuffer(ctx.index_bind.handle)), ctx.index_bind.offset,
                                   u64(ctx.index_bind.type)};
    draw.index = hash(index.data(), sizeof(index), 0x1DE8ull);
    const bool bindless = pipeline->HasBindless();
    const bool mod = pipeline->HasModPush();
    draw.push = bindless || mod;
    u64 push = hash(&bindless, sizeof(bindless), hash(&mod, sizeof(mod), 0x9055ull));
    push = hash(&ctx.bindless_push, sizeof(ctx.bindless_push), push);
    push = hash(&ctx.mod_push, sizeof(ctx.mod_push), push);
    draw.push_data = push;
    V2Series::Note(draw, BbStats::gpu_frames.load(std::memory_order_relaxed));
}

/// The guest memory a draw reads, in its breadcrumb: a GPU stuck in the draw is reported with it
/// (a stalled read of the game's memory on NVIDIA, whose hangs show no fault).
static void NoteCrumbReads(Breadcrumbs::Crumb& crumb, const GraphicsPipeline* pipeline,
                           const auto& regs, bool is_indexed, u32 index_offset) {
    u32 n = 0;
    const auto add = [&](char kind, u64 address, u32 size) {
        if (address && n < Breadcrumbs::Crumb::MaxReads) {
            crumb.read_kinds[n] = kind;
            crumb.reads[n] = address;
            crumb.read_sizes[n++] = size;
        }
    };
    if (is_indexed) {
        const u32 index_size = regs.index_buffer_type.index_type == Gcn::IndexType::Index16 ? 2u : 4u;
        add('i', regs.index_base_address.template Address<VAddr>() + u64(index_offset) * index_size,
            regs.num_indices * index_size);
    }
    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    if (const auto& fetch = pipeline->GetFetchShader()) {
        for (const auto& attribute : fetch->attributes) {
            const auto sharp = attribute.GetSharp(vs);
            add('v', sharp.base_address, sharp.GetSize());
        }
    }
    for (const auto* stage : {&vs, pipeline->GetStages()[u32(Shader::SwStage::Fragment)]}) {
        if (!stage) {
            continue;
        }
        for (const auto& buffer : stage->buffers) {
            if (!buffer.IsSpecial()) {
                const auto sharp = buffer.GetSharp(*stage);
                add('b', sharp.base_address, sharp.GetSize());
            }
        }
        for (const auto& image : stage->images) {
            add('t', image.GetSharp(*stage).Address(), 0);
        }
    }
}

/// BB_FG_EARLY_RETIRE (default 1, 0 off): with frame generation the game's frame counts as finished
/// (BbGnm::NoteFramesRetired, which the game's next frame waits for) once the GPU has run its
/// display pass, before the interpolation: that reads only the port's own images, so the game
/// goes on with its next frame meanwhile instead of waiting ~3 ms more (Deck: 35.1 -> 38.8 FPS).
/// The frame's last work is its display pass (checked: guest work recorded after it and before
/// the frame's end is counted and reported).
static bool EarlyRetire() {
    static const bool on = [] {
        const char* env = bb_env("BB_FG_EARLY_RETIRE");
        return !env || env[0] != '0';
    }();
    return on;
}

void Rasterizer::NoteFrameEndTask(u64 frame) {
    if (early_retired != 0 && frame == early_retired && work_after_early > 0) {
        ++early_unsafe;
    }
    if (early_retired != 0 && (early_frames & (early_frames - 1)) == 0 && early_frames >= 64) {
        std::printf("Frame generation: %llu frames retired before the interpolation, %llu of them "
                    "with game work after their display pass\n",
                    static_cast<unsigned long long>(early_frames),
                    static_cast<unsigned long long>(early_unsafe));
    }
    frame_end_task = frame;
    early_retired = 0;
}

void Rasterizer::RecordPendingFrameGeneration() {
    if (!upscaler->HasPendingInterpolation()) {
        return;
    }
    // The frame after the last frame end seen: this display pass's. Not before one was seen
    // (frame numbers start at the first sceGnmSubmitDone).
    if (EarlyRetire() && frame_end_task != 0 && early_retired == 0 &&
        upscaler->FrameGenerationWanted()) {
        const u64 frame = frame_end_task + 1;
        SignalAfterGpu([frame] { BbGnm::NoteFramesRetired(frame); });
        Flush(); // its own submission: the interpolation's is the next one
        early_retired = frame;
        work_after_early = 0;
        ++early_frames;
    }
    upscaler->RunPendingInterpolation();
}

namespace {
/// A draw that changes nothing (#352): no color target it may write, no depth or stencil test,
/// no pixel shader, a vertex shader writing no memory. The game issues ~14 a frame (vs 89cda9e4),
/// each a render pass of its own of 32768x32768 with nothing attached. Off by default: leaving
/// them out changed nothing measurable (RX 7800 XT, 2026-10-27: 137-139 against 137-142 FPS);
/// BB_SKIP_NOOP_DRAWS=1: left out.
bool IsNoopDraw(const Gcn::Regs& regs, const Vulkan::GraphicsPipeline* pipeline) {
    static const bool skip = bb_env_on("BB_SKIP_NOOP_DRAWS");
    if (!skip || pipeline->GetStages()[u32(Shader::SwStage::Fragment)] != nullptr) {
        return false;
    }
    const auto& key = pipeline->GetGraphicsKey();
    if (regs.color_control.mode != Gcn::ColorControl::OperationMode::Disable) {
        for (s32 cb = 0; cb < std::bit_width(key.mrt_mask); ++cb) {
            if (regs.color_buffers[cb] && regs.color_target_mask.GetMask(cb) &&
                (key.mrt_mask & (1u << cb)) != 0) {
                return false;
            }
        }
    }
    if ((regs.depth_control.depth_enable && regs.depth_buffer.DepthValid()) ||
        (regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid())) {
        return false;
    }
    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    if (vs.uses_dma || std::ranges::any_of(vs.buffers, [](const auto& b) { return b.is_written; }) ||
        std::ranges::any_of(vs.images, [](const auto& i) { return i.is_written; })) {
        return false;
    }
    static std::atomic<u32> told{0};
    if (told.fetch_add(1, std::memory_order_relaxed) < 4) {
        std::printf("GPU: draws without any output left out (vs %016llx; BB_SKIP_NOOP_DRAWS=1)\n",
                    static_cast<unsigned long long>(vs.pgm_hash));
    }
    return true;
}
} // namespace

void Rasterizer::NoteInPlaceVertexReads(const GraphicsPipeline* pipeline, bool is_indexed,
                                        u32 index_offset) {
    const auto& regs = Regs();
    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto [base_vertex, first_instance] = GetDrawOffsets(regs, vs, pipeline->GetFetchShader());
    Motion::VertexRange range{base_vertex, regs.num_indices};
    if (is_indexed) {
        const u32 index_size =
            regs.index_buffer_type.index_type == Gcn::IndexType::Index16 ? 2u : 4u;
        const VAddr address = regs.index_base_address.Address<VAddr>() + u64(index_offset) * index_size;
        const u64 bytes = u64(regs.num_indices) * index_size;
        range = {};
        if (address && memory->ClampRangeSize(address, bytes) == bytes) {
            const auto* data = reinterpret_cast<const void*>(address);
            const bool restart = regs.enable_primitive_restart != 0;
            range = index_size == 2
                        ? Motion::IndexedRange(std::span(static_cast<const u16*>(data), regs.num_indices),
                                               s32(base_vertex), restart)
                        : Motion::IndexedRange(std::span(static_cast<const u32*>(data), regs.num_indices),
                                               s32(base_vertex), restart);
        }
    }
    static u64 bound = 0, read = 0, draws = 0, frames_start = 0;
    static std::unordered_set<u64> pages; // 4 KiB pages read, this frame
    static u64 unique = 0, pages_frame = 0;
    const u64 frame = BbStats::frame_number.load(std::memory_order_relaxed);
    if (frame != pages_frame) {
        unique += pages.size();
        pages.clear();
        pages_frame = frame;
    }
    ++draws;
    for (const auto& [base, stride, size] : in_place_streams) {
        bound += size;
        const u64 begin = std::min<u64>(u64(range.first) * stride, size);
        const u64 end = std::min<u64>(u64(range.first + range.count) * stride, size);
        read += end - begin;
        for (u64 page = (base + begin) >> 12; end > begin && page <= (base + end - 1) >> 12; ++page) {
            pages.insert(page);
        }
    }
    if (frames_start == 0) {
        frames_start = frame;
    }
    static u32 printed = 0;
    const u32 now = BbStats::coarse_second.load(std::memory_order_relaxed);
    if (now - printed >= 2 && frame > frames_start) {
        const double f = double(frame - frames_start);
        std::printf("Vertex in place reads (KiB/frame): %.0f draws, bound %.0f, read by indices "
                    "%.0f, unique pages %.0f\n",
                    draws / f, bound / f / 1024.0, read / f / 1024.0, unique * 4.0 / f);
        printed = now;
        bound = read = draws = unique = 0;
        frames_start = frame;
    }
}

void Rasterizer::DrawRecord(const GraphicsPipeline* pipeline, const PreparedDraw* used_prepared,
                            bool is_indexed, u32 index_offset) {
    auto& ctx = draw_bindings;
    const bool split_verify = draw_split_verify;
    BB_SECTION(DrawRecord);
    if (PassMt::Enabled()) {
        PassMt::NoteDraw();
        // Before this draw's first BindResources: a generation move during it must reject the
        // pass this draw opens (a pass's slices are captured after binding).
        PassMt::NotePassStart(PassGeneration());
    }
    FlushForIdleGpu();
    buffer_cache.NewPacket();
    if (DrawPipe::OnStageB()) {
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
    }
    const auto& regs = Regs();
    ++work_after_early;
    // Frame generation goes after the display pass's draw, so on leaving this function.
    struct AfterDisplayPass {
        Rasterizer* self = nullptr;
        bool display_pass = false;
        ~AfterDisplayPass() {
            if (self) {
                self->RecordPendingFrameGeneration();
                if (self->inf_taa_fsr) {
                    self->inf_taa_fsr->OnDisplayPassDrawn();
                }
                // Without the draw pipe stage A is this thread: the frame's phase ends here.
                if (display_pass && !DrawPipe::OnStageB()) {
                    ++self->inf_jitter_phase;
                    self->inf_jitter_copies = 0;
                }
            }
        }
    } after_display_pass;
    // bbport: the pass copying a finished frame to a display buffer; the previous draw's
    // target is that frame.
    const bool display_pass = regs.color_buffers[0] &&
                              FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address());
    // BB_GPU_PROFILE: the display pass is the frame boundary. It used to be NoteFrameStart's
    // job, but that runs only with camera motion (an upscaler), so with BB_UPSCALER=none the
    // profile's slices never rotated and never printed.
    if (display_pass) {
        if (auto* profiler = GpuProfiler::Get()) {
            profiler->BeginFrame();
        }
    }
    if (display_pass && (camera_motion->Enabled() || inf_taa_fsr->Enabled() ||
                         inf_taa_fsr->SceneJitterEnabled())) {
        after_display_pass.self = this;
        after_display_pass.display_pass = true;
    }
    if (camera_motion->Enabled() && regs.color_buffers[0] && display_pass) {
        scene_started = false;
        DumpTracedInputs();
        DumpPassImages('p');
        upscaler->OnDisplayPassStart(regs.color_buffers[0].Address());
        vbao->OnDisplayPass(ctx.cb_descs[0].first);
        camera_motion->OnDisplayPass(ctx.cb_descs[0].first);
        if (upscaler->OnFrameStart()) {
            object_motion->InvalidateHistory();
            camera_motion->InvalidateHistory();
        }
        camera_motion->SetJitter(upscaler->Jitter());
        object_motion->OnFrameStart();
        NoteFrameStart();
        static const char* scene_debug = bb_env("BB_SCENE_DEBUG");
        scene_debug_frame = scene_debug && std::remove(scene_debug) == 0;
        scene_targets->debug = scene_debug_frame;
    }
    // bbport: the game's display pass replaced by FSR 1 over the finished frame (inFAMOUS,
    // BB_INF_FSR1=1): the previous draw's target is the frame, the host image is presented.
    // One upscaler at a time: with the generic upscaler on, its (possibly reduced) scene is not
    // the finished frame this path expects, so leave the display pass alone (as the TAA hook).
    if (inf_display_fsr1 && regs.color_buffers[0] && display_pass &&
        !upscaler->Accumulating() && !upscaler->RasterScaling()) {
        const VideoCore::ImageInfo display_info{regs.color_buffers[0], CbExtent(0)};
        if (inf_display_fsr1->OnDisplayDraw(regs.color_buffers[0].Address(), ctx.cb_descs[0].first,
                                            display_info.pixel_format)) {
            if (!camera_motion->Enabled()) {
                NoteFrameStart();
            }
            return;
        }
    }
    // BB_SKIP_PS=hash[,hash...] (diagnostics): draws with these pixel shaders are left out.
    static const std::vector<u64> skipped_ps = [] {
        std::vector<u64> hashes;
        if (const char* env = bb_env("BB_SKIP_PS")) {
            for (const char* at = env; *at;) {
                char* end = nullptr;
                hashes.push_back(std::strtoull(at, &end, 16));
                at = *end ? end + 1 : end;
            }
        }
        return hashes;
    }();
    if (!skipped_ps.empty()) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        if (ps && std::ranges::find(skipped_ps, ps->pgm_hash) != skipped_ps.end()) {
            return;
        }
    }
    if (IsNoopDraw(regs, pipeline)) {
        return;
    }
    // BB_SHADER_V2=verify2: once a program pair agreed, its later draws run the old pipeline
    // only (the frame keeps the old result, and the pair pays no copies again). The old pipeline
    // was selected by the GPU command thread for the v2 pipeline pointer.
    const bool verify2_candidate = ShaderV2::Verify2() && v2_real_verify != nullptr &&
                                   pipeline->V2Stages() != 0;
    if (verify2_candidate) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        const u64 vs_hash = pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash;
        const u64 ps_hash = ps != nullptr ? ps->pgm_hash : 0;
        if (const GraphicsPipeline* old = Verify2OldGraphics(pipeline, {}, false);
            old != nullptr && v2_real_verify->DrawDone(vs_hash, ps_hash)) {
            pipeline = old;
            used_prepared = nullptr;
        }
    }
    // bbport: the key guide icons for the device in use (a change: uploaded before this draw).
    prompts->Update();
    ctx.bind_prepared = used_prepared;
    motion_draw = pipeline->GetGraphicsKey().motion_vectors;
    motion_geometry = 0;

    // BB_EXP_FINISH_BEFORE_TARGET=addr (experiment, the flicker): the GPU runs everything before
    // a draw into that color target before the draw is recorded.
    static const VAddr finish_target = [] {
        const char* env = bb_env("BB_EXP_FINISH_BEFORE_TARGET");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    if (finish_target && Regs().color_buffers[0] &&
        Regs().color_buffers[0].Address() == finish_target) {
        scheduler.Finish();
    }
    // BB_PASS_DUMP_AT=addr (diagnostics): BB_PASS_DUMP's images also before the first draw of a
    // pass into that color target ('q' files).
    static const VAddr dump_at = [] {
        const char* env = bb_env("BB_PASS_DUMP_AT");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    if (dump_at && Regs().color_buffers[0] && Regs().color_buffers[0].Address() == dump_at &&
        !scheduler.IsRendering()) {
        const auto* q_ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        std::printf("Pass dump q stages vs %08x ps %08x\n",
                    u32(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash), u32(q_ps ? q_ps->pgm_hash : 0));
        DumpPassImages('q');
    }
    // BB_EXP_TRANSIT_TARGET=addr (experiment): the target image goes through TransferSrcOptimal
    // before the first draw of a pass into it (what BB_PASS_DUMP_AT does, without the copy).
    static const VAddr transit_target = [] {
        const char* env = bb_env("BB_EXP_TRANSIT_TARGET");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    if (transit_target && Regs().color_buffers[0] &&
        Regs().color_buffers[0].Address() == transit_target && !scheduler.IsRendering()) {
        VideoCore::Image* found = nullptr;
        texture_cache.ForEachImageInRegion(transit_target, 1, [&](VideoCore::ImageId, VideoCore::Image& image) {
            if (image.info.guest_address == transit_target) found = &image;
        });
        if (found) {
            runtime.Transit(found, vk::ImageLayout::eTransferSrcOptimal,
                            vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferRead);
            runtime.FlushBarriers();
        }
    }
    // BB_EXP_BARRIER_TARGET=addr (experiment): a full memory barrier before each draw into that
    // color target (its render pass is ended first).
    static const VAddr barrier_target = [] {
        const char* env = bb_env("BB_EXP_BARRIER_TARGET");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    if (barrier_target && Regs().color_buffers[0] &&
        Regs().color_buffers[0].Address() == barrier_target) {
        scheduler.EndRendering();
        scheduler.Record([](vk::CommandBuffer cmd) {
            const vk::MemoryBarrier2 all{
                .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
                .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                .dstAccessMask = vk::AccessFlagBits2::eMemoryWrite | vk::AccessFlagBits2::eMemoryRead,
            };
            cmd.pipelineBarrier2({.memoryBarrierCount = 1, .pMemoryBarriers = &all});
        });
    }
    const size_t prepared_before = split_verify ? scheduler.CurrentRecordBytes() : 0;
    PrepareRenderState(pipeline, ctx);
    // BB_SKIP_EMPTY_DRAWS=1 (experiment): a draw without a pixel shader, colour targets or a depth
    // or stencil test writes nothing here (the game's depth decompress and resummarize passes:
    // full-screen, a 16384x16384 area; 1.75 ms a frame on a Steam Deck). Their samples still
    // reach the occlusion count otherwise; skipped, they do not.
    static const bool skip_empty = bb_env_on("BB_SKIP_EMPTY_DRAWS");
    const bool empty_draw =
        !pipeline->GetStages()[u32(Shader::SwStage::Fragment)] && !ctx.db_desc.first &&
        std::ranges::none_of(std::span{ctx.cb_descs}.first(std::bit_width(
                                 pipeline->GetGraphicsKey().mrt_mask)),
                             [](const auto& cb) { return bool(cb.first); });
    // The game's depth decompress passes (DB_RENDER_CONTROL compress disables, resummarize,
    // decompress): Vulkan keeps the depth compression itself, so they are drawn without the depth
    // buffer, i.e. without any output, over a 16384x16384 area: 0.5-1.7 ms a frame of rasterizing
    // on a Steam Deck, more with a reduced preset live. Skipped (BB_KEEP_DECOMPRESS_DRAWS=1: drawn).
    static const bool keep_decompress = bb_env_on("BB_KEEP_DECOMPRESS_DRAWS");
    const auto& render_control = Regs().depth_render_control;
    const bool decompress_pass = render_control.depth_compress_disable ||
                                 render_control.stencil_compress_disable ||
                                 render_control.resummarize_enable || render_control.decompress_enable;
    if (empty_draw && (skip_empty || (decompress_pass && !keep_decompress))) {
        ctx.bind_prepared = nullptr;
        return;
    }
    NoteUpscalerDraw(pipeline, ctx);
    const PreparedDraw* draw_prepared = ctx.bind_prepared;
    // bbport: vertex and index buffers are resolved while the helper binds textures (their
    // commands are recorded after BeginRendering, as before).
    ctx.draw_inputs = {pipeline, draw_prepared, index_offset, is_indexed, true, false};
    read_draw = {pipeline, index_offset, is_indexed};
    ui_trace_draw = {index_offset, is_indexed};
    // The frame debugger's key must describe this draw only: ResolveVertexBuffers leaves these
    // alone when a draw has no vertex bindings, and a non-indexed draw would inherit the index
    // address of the previous one.
    ctx.census_guest_vertices = 0;
    ctx.census_guest_index = 0;
    // Without the draw pipe, this thread packs and records the draw: pick the pass's jitter
    // before its constants are copied. With it, PostDraw did so on stage A.
    if (!DrawPipe::OnStageB()) {
        UpdateJitterPass(pipeline);
    }
    const bool bound = BindResources(pipeline, ctx);
    if (split_verify && scheduler.CurrentRecordBytes() != prepared_before) {
        split_prepare_records.fetch_add(1, std::memory_order_relaxed);
    }
    ctx.bind_prepared = nullptr; // indirect draws and dispatches bind without prepared sharps
    bool inputs_resolved = ctx.draw_inputs.resolved;
    ctx.draw_inputs.pending = false;
    if (!bound) {
        read_draw = {};
        return;
    }
    // bbport frame debugger: hide this draw, or isolate one. A display pass always goes through:
    // skipping it would leave the presented image unchanged. The key is computed only while a
    // capture or a filter is on (`WantsDraws` is two relaxed loads otherwise).
    u64 debug_key = 0;
    if (FrameCapture::WantsDraws()) {
        const auto [debug_vertex, debug_instance] = GetDrawOffsets(
            regs, pipeline->GetStage(Shader::SwStage::Vertex), pipeline->GetFetchShader());
        debug_key = FrameDebugKey(pipeline, ctx, is_indexed, index_offset, regs.num_indices,
                                  regs.num_instances.NumInstances(), debug_vertex, debug_instance);
        if (!display_pass && FrameCapture::ShouldSkip(debug_key)) {
            read_draw = {};
            ResetBindings(false, ctx);
            scheduler.KickRecording();
            return;
        }
    }
    // bbport: FSR 3 in place of inFAMOUS's own TAA resolve (BB_INF_TAA_FSR=1). The compute
    // dispatch lands where the guest draw would; its colour and depth are already bound.
    // One temporal upscaler at a time: with the generic upscaler on, its (possibly reduced)
    // scene is not the input this module expects, so leave the game's resolve alone.
    if (inf_taa_fsr->Enabled() && !upscaler->Accumulating() && !upscaler->RasterScaling() &&
        std::popcount(pipeline->GetGraphicsKey().mrt_mask) == 1 && !ctx.db_desc.first) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        // The phase its packet carried on stage A: the scene draws of this frame had the same,
        // and so did the camera copies (the count says whether any were actually shifted).
        const u32 jitter_phase =
            DrawPipe::OnStageB() ? packet_jitter_phase : inf_jitter_phase;
        const u32 jitter_copies =
            DrawPipe::OnStageB() ? packet_jitter_copies : inf_jitter_copies;
        const std::array<float, 2> game_jitter =
            DrawPipe::OnStageB() ? packet_game_jitter : inf_game_jitter;
        // BB_PASS_DUMP=scene-color0,scene-depth: at the display pass the game may already have
        // cleared or reused the scene targets (the native TAA resolve in modes 3/4 does not keep
        // the depth alive the way the FSR replacement does). The TAA resolve draw still has them.
        if (ps && inf_taa_fsr->IsTaaResolve(ps->pgm_hash)) {
            static const bool log_jitter = bb_env_on("BB_INF_JITTER_LOG_TARGETS");
            static u64 logged_frame = ~0ull;
            const u64 frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
            if (log_jitter && frame != logged_frame) {
                logged_frame = frame;
                std::printf("Inf jitter: copies %u packet %u phase %u\n", inf_jitter_copies,
                            jitter_copies, jitter_phase);
            }
            DumpPassImages('t');
        }
        if (ps && inf_taa_fsr->OnTaaDraw(ps->pgm_hash, ctx.cb_descs[0].first, ctx.bound_images,
                                         jitter_phase, jitter_copies, game_jitter)) {
            ctx.bind_prepared = nullptr;
            ctx.draw_inputs = {};
            read_draw = {};
            ResetBindings(false, ctx);
            scheduler.KickRecording();
            return;
        }
    }
    // BB_EXP_EXTRA_BREAKS=N (experiment): the render pass ended before every Nth draw, to measure
    // what a break costs.
    static const u32 extra_breaks = [] {
        const char* env = bb_env("BB_EXP_EXTRA_BREAKS");
        return env ? u32(std::strtoul(env, nullptr, 10)) : 0u;
    }();
    // Experiment bit 256: a break before every 10th draw, switched while the game runs.
    const u32 every = BbToggle::Experiment(256) ? 10u : extra_breaks;
    if (every) {
        static u32 draws = 0;
        if (++draws % every == 0) {
            scheduler.EndRendering();
        }
    }
    ++work_total;
    const auto& state = BeginRendering(pipeline, ctx);
    CutPendingPassBefore(state);

    // BB_SHADER_V2=verify2: a pass the copies cannot represent (MSAA, layers, a feedback loop,
    // an upscaler/reduced proxy, an unsupported format) runs the old pipeline for this draw, so
    // the frame stays the old one. The v2 pair is retried on a later draw of the same pair.
    bool verify2_draw = verify2_candidate && pipeline->V2Stages() != 0;
    if (verify2_draw && !Verify2CanCapture(state, ctx)) {
        if (const GraphicsPipeline* old = Verify2OldGraphics(pipeline, {}, false)) {
            ResetBindings(false, ctx);
            pipeline = old;
            used_prepared = nullptr;
            ctx.bind_prepared = nullptr;
            ctx.draw_inputs = {pipeline, nullptr, index_offset, is_indexed, true, false};
            read_draw = {pipeline, index_offset, is_indexed};
            if (!BindResources(pipeline, ctx)) {
                ResetBindings(false, ctx);
                return;
            }
            inputs_resolved = ctx.draw_inputs.resolved;
        }
        verify2_draw = false;
    }

    if (!inputs_resolved) {
        ResolveVertexBuffers(pipeline, draw_prepared, ctx);
        if (is_indexed) {
            ResolveIndexBuffer(index_offset, ctx);
        }
    }
    read_draw = {};
    EmitVertexBuffers(ctx);
    if (is_indexed) {
        EmitIndexBuffer(ctx);
    }
    if (VertexInPlaceDiag() && !in_place_streams.empty()) {
        NoteInPlaceVertexReads(pipeline, is_indexed, index_offset);
    }

    if (ctx.needs_barrier) {
        runtime.FlushBarriers();
        V2SetSkip::Invalidate();
    }

    ScaleToTarget(pipeline, ctx);
    if (motion_draw && motion_geometry) {
        BB_SECTION(Motion);
        const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
        const auto [base_vertex, first_instance] =
            GetDrawOffsets(regs, vs, pipeline->GetFetchShader());
        const u32 index_size =
            regs.index_buffer_type.index_type == Gcn::IndexType::Index16 ? 2u : 4u;
        const VAddr index_address = is_indexed
            ? regs.index_base_address.Address<VAddr>() + u64(index_offset) * index_size : 0;
        // Without a character-size skeleton the draw is gated on its bone palette changing
        // since last frame (model constants follow the camera, the palette does not). The
        // check comes first: most gated draws are static world pieces with long index lists.
        static const bool all_motion = bb_env_on("BB_OBJECT_MOTION_ALL");
        // Instanced draws (foliage) hash their per-instance matrices into the draw's identity and
        // every draw anchors its object by the first bone's translation (Motion::Draw, Anchor).
        const u32 instances = regs.num_instances.NumInstances();
        // BB_V2_INSTANCE_MOTION: a v2 program that takes a world matrix per instance and has no
        // bones: its instances find their history by the hash of their matrices, not by their
        // index and the draw's instance count (culling repacks them every frame).
        const GcnV2::Plan::MotionPlan* instance_plan = nullptr;
        if (instances > 1 && V2InstanceMotionEnabled() && object_motion->Enabled()) {
            const auto* plan = pipeline->V2MotionPlan(u32(Shader::SwStage::Vertex));
            if (plan != nullptr && plan->has_instance_matrix && !plan->has_bone_palette &&
                HashV2Instances(*plan, instances, first_instance)) {
                instance_plan = plan;
            }
        }
        // BB_V2_MOTION_LOG=1: the first instanced draws that have an instance matrix in the plan.
        static const bool motion_log = bb_env_on("BB_V2_MOTION_LOG");
        if (motion_log && instances > 1) {
            static u32 told = 0;
            const auto* plan = pipeline->V2MotionPlan(u32(Shader::SwStage::Vertex));
            if (plan != nullptr && plan->has_instance_matrix && told++ < 24) {
                std::printf("V2 instance motion: vs %016llx instances %u first %u bones %d "
                            "procedural %d hashed %d (stride %u, buffer %llu bytes)\n",
                            (unsigned long long)vs.pgm_hash, instances, first_instance,
                            int(plan->has_bone_palette), int(plan->has_procedural_vertex_offset),
                            int(instance_plan != nullptr), v2_motion.instance_stride,
                            (unsigned long long)v2_motion.instance_size);
            }
        }
        bool gated = !all_motion && instance_plan == nullptr;
        u64 palette = 0, instance_data = 0;
        Motion::Anchor anchor{};
        if (instance_plan == nullptr) {
        BB_SECTION(MotionHash);
        for (const auto& resource : vs.buffers) {
            if (resource.IsSpecial()) continue;
            const auto buffer = resource.GetSharp(vs);
            const u32 size = buffer.GetSize();
            if (!buffer.Valid() || buffer.GetStride() != 16) continue;
            const auto role = Motion::ClassifyBuffer(size);
            if (role == Motion::BufferRole::Other) continue;
            const VAddr address = buffer.base_address;
            if (!memory->IsValidGpuMapping(address, 0) ||
                memory->ClampRangeSize(address, size) != size) {
                continue;
            }
            const void* data = reinterpret_cast<const void*>(address);
            if (!anchor.valid) {
                const float* bone = static_cast<const float*>(data);
                anchor = {bone[3], bone[7], bone[11], true};
            }
            // The instances' 3x4 world matrices (a 48-byte stride buffer) up to the instance count;
            // past them and in the other buffers the game leaves per-frame data.
            if (instances > 1 && size % 48 == 0) {
                instance_data = XXH3_64bits_withSeed(data, std::min<u64>(size, u64(instances) * 48),
                                                     instance_data | 1);
            }
            if (role == Motion::BufferRole::Skeleton) {
                gated = false;
            } else if (gated) {
                palette = XXH3_64bits_withSeed(data, size, palette);
            }
        }
        }
        if (object_motion->Tracing()) {
            std::printf("Motion trace: vs %016llx geometry %llx indices %llx count %u inst %u gated %d",
                        (unsigned long long)vs.pgm_hash, (unsigned long long)motion_geometry,
                        (unsigned long long)index_address, regs.num_indices,
                        regs.num_instances.NumInstances(), int(gated));
            for (const auto& resource : vs.buffers) {
                if (resource.IsSpecial()) continue;
                const auto buffer = resource.GetSharp(vs);
                if (!buffer.Valid() || buffer.GetStride() != 16) continue;
                const u32 size = buffer.GetSize();
                const VAddr address = buffer.base_address;
                std::printf(" | buf %u @%llx", size, (unsigned long long)address);
                if (size >= 48 && memory->IsValidGpuMapping(address, 0) &&
                    memory->ClampRangeSize(address, 48) == 48) {
                    const float* m = reinterpret_cast<const float*>(address);
                    std::printf(" t0 %.2f %.2f %.2f", m[3], m[7], m[11]);
                    const u32 head = std::min<u32>(size, regs.num_instances.NumInstances() * 48);
                    std::printf(" h %08x/%08x", u32(XXH3_64bits(m, size)), u32(XXH3_64bits(m, head)));
                }
            }
            std::printf("\n");
        }
        ctx.push_data.motion_param = 0;
        bool moving = !gated;
        if (!moving) {
            BB_SECTION(MotionGate);
            moving = object_motion->Moving({.shader = vs.pgm_hash,
                                             .geometry = motion_geometry,
                                             .indices = index_address,
                                             .index_count = regs.num_indices,
                                             .instances = instances,
                                             .first_instance = first_instance},
                                            palette, anchor);
        }
        if (moving) {
            Motion::VertexRange range{base_vertex, regs.num_indices};
            u64 topology = 0;
            if (is_indexed) {
                range = {};
                const u64 bytes = u64(regs.num_indices) * index_size;
                if (index_address && memory->IsValidGpuMapping(index_address, 0) &&
                    memory->ClampRangeSize(index_address, bytes) == bytes) {
                    const bool restart = regs.enable_primitive_restart != 0;
                    const u32 count = regs.num_indices;
                    BB_SECTION(MotionIndex);
                    const auto scanned = object_motion->IndexRange(
                        {index_address, count, index_size, s32(base_vertex), restart}, [&] {
                            const auto* data = reinterpret_cast<const void*>(index_address);
                            const auto scan_range =
                                index_size == 2
                                    ? Motion::IndexedRange(
                                          std::span(static_cast<const u16*>(data), count),
                                          s32(base_vertex), restart)
                                    : Motion::IndexedRange(
                                          std::span(static_cast<const u32*>(data), count),
                                          s32(base_vertex), restart);
                            return Motion::IndexRangeCache::Result{scan_range,
                                                                   XXH3_64bits(data, bytes)};
                        });
                    range = scanned.range;
                    topology = scanned.topology;
                }
            }
            BB_SECTION(MotionPrepare);
            if (instance_plan != nullptr) {
                ctx.push_data.motion_param = object_motion->PrepareInstancedDraw({
                    .shader = vs.pgm_hash,
                    .geometry = motion_geometry,
                    .indices = index_address,
                    .topology = topology,
                    .index_count = regs.num_indices,
                    .instances = instances,
                    .first_instance = first_instance,
                    .vertices = range,
                }, v2_instance_hashes, !instance_plan->has_procedural_vertex_offset ||
                                           v2_motion.camera_relative);
            } else
            ctx.push_data.motion_param = object_motion->PrepareDraw({
                .shader = vs.pgm_hash,
                .geometry = motion_geometry,
                .indices = index_address,
                .topology = topology,
                .instance_data = instance_data,
                .index_count = regs.num_indices,
                .instances = instances,
                .first_instance = first_instance,
                .vertices = range,
            }, anchor);
        }
    }
    // BB_TRACE_SHADER with BB_GPU_PROFILE: a mark before the traced vertex shader's draws too.
    if (auto* profiler = GpuProfiler::Get()) {
        static const char* traced = bb_env("BB_TRACE_SHADER");
        const u64 vs_hash = pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash;
        if (traced && std::strtoull(traced, nullptr, 16) == vs_hash) {
            profiler->Mark(vs_hash ^ 0xBEF0'0000ull, [&] {
                return fmt::format("the draw of vs {:016x} (from before its pass begins)", vs_hash);
            });
        }
    }
    // Geometry drawn with the scene depth is jittered, full-screen passes are not (a shifted
    // full-screen quad leaves an edge column unwritten).
    // BB_TRACE_GPU_INPUTS=vs hash (diagnostics, the flicker): the buffer ranges this draw reads
    // (descriptors and vertex streams), copied by the GPU at the next display pass (DumpPassImages).
    if (static const u64 trace_inputs = [] {
            const char* env = bb_env("BB_TRACE_GPU_INPUTS");
            return env ? std::strtoull(env, nullptr, 16) : 0ull;
        }();
        trace_inputs && pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash == trace_inputs) {
        traced_inputs.clear();
        for (const auto& info : ctx.buffer_infos) {
            if (info.buffer && info.range != VK_WHOLE_SIZE && info.range <= 65536) {
                traced_inputs.push_back({info.buffer, info.offset, info.range});
            }
        }
        for (u32 i = 0; i < ctx.vertex_binds.num_buffers; ++i) {
            if (ctx.vertex_binds.host_buffers[i] && ctx.vertex_binds.host_sizes[i] <= 65536) {
                traced_inputs.push_back({ctx.vertex_binds.host_buffers[i], ctx.vertex_binds.host_offsets[i],
                                         ctx.vertex_binds.host_sizes[i]});
            }
        }
        traced_inputs_frame = BbStats::gpu_frames.load(std::memory_order_relaxed);
    }
    const bool census_pass_begins = DrawCensus::Enabled() && scheduler.WillBeginRendering(state);
    const auto& vs_info = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto& fetch_shader = pipeline->GetFetchShader();
    const auto [vertex_offset, instance_offset] = GetDrawOffsets(regs, vs_info, fetch_shader);
    const u32 num_indices = regs.num_indices;
    const u32 num_instances = regs.num_instances.NumInstances();
    const u32 first_vertex = vertex_offset;
    const u32 first_instance = instance_offset;
    VerifyDraw verify{};
    const bool verify_draw =
        (ShaderV2::Verify() || verify2_draw) && pipeline->V2Stages() != 0;
    if (verify_draw) {
        verify.num_indices = num_indices;
        verify.num_instances = num_instances;
        verify.first_vertex = first_vertex;
        verify.first_instance = first_instance;
    }
    BeginDraw(pipeline, state, is_indexed,
              regs.num_indices > 6 || regs.num_instances.NumInstances() > 1, ctx,
              verify_draw ? &verify : nullptr);

    if (DrawCensus::Enabled()) {
        NoteDrawCensus(pipeline, state, census_pass_begins, is_indexed, vertex_offset,
                       instance_offset, ctx);
    }
    if (V2Series::CensusEnabled()) {
        NoteV2SeriesCensus(pipeline, scheduler.WillBeginRendering(state), ctx);
    }

    // The handle is taken where the draw is recorded: a deferred compile may still run.
    const Pipeline* const pipe = pipeline;
    // BB_TRACE_PIPELINE=vs hash (diagnostics, the flicker): its pipeline handle and push data,
    // printed when they differ from its previous draw.
    if (static const u64 traced_pipeline = [] {
            const char* env = bb_env("BB_TRACE_PIPELINE");
            return env ? std::strtoull(env, nullptr, 16) : 0ull;
        }();
        traced_pipeline && vs_info.pgm_hash == traced_pipeline) {
        static VkPipeline last_handle{};
        static std::array<float, 4> last_push{};
        const std::array<float, 4> push{ctx.push_data.xscale, ctx.push_data.xoffset, ctx.push_data.yscale,
                                        ctx.push_data.yoffset};
        static u32 prints = 0;
        const vk::Pipeline handle = pipeline->Handle();
        if ((VkPipeline(handle) != last_handle || push != last_push) && prints++ < 2000) {
            std::printf("Pipeline trace: gpu frame %llu vs %016llx handle %p push %g %g %g %g "
                        "clipoff %d vte %#x\n",
                        (unsigned long long)BbStats::gpu_frames.load(std::memory_order_relaxed),
                        (unsigned long long)vs_info.pgm_hash, (void*)VkPipeline(handle), push[0],
                        push[1], push[2], push[3], int(regs.IsClipDisabled()),
                        std::bit_cast<u32>(regs.viewport_control));
            last_handle = handle;
            last_push = push;
        }
    }
    const auto* ps_info = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    Breadcrumbs::Crumb crumb{
        .kind = is_indexed ? Breadcrumbs::Kind::DrawIndexed : Breadcrumbs::Kind::Draw,
        .hash = {vs_info.pgm_hash, ps_info ? ps_info->pgm_hash : 0},
        .program = {vs_info.ProgramBase(), ps_info ? ps_info->ProgramBase() : 0},
        .count = {num_indices, num_instances, 0},
    };
    // On NVIDIA by default (its hangs give no fault address): it costs the recording thread a
    // few T# and V# reads a draw. BB_BREADCRUMB_READS=1 / 0: on / off everywhere.
    static const bool crumb_reads = [&] {
        const char* env = bb_env("BB_BREADCRUMB_READS");
        return env ? env[0] == '1' : instance.GetVendorID() == 0x10de;
    }();
    if (crumb_reads && Breadcrumbs::Enabled()) {
        NoteCrumbReads(crumb, pipeline, regs, is_indexed, index_offset);
    }
    const Scissors check_scissors =
        DynCheck::Enabled() ? scheduler.GetDynamicState().CurrentScissors() : Scissors{};
    const Viewports check_viewports =
        DynCheck::Enabled() ? scheduler.GetDynamicState().CurrentViewports() : Viewports{};
    const u64 check_vs = vs_info.pgm_hash, check_ps = ps_info ? ps_info->pgm_hash : 0;
    // BB_GPU_PROFILE=1 with BB_GPU_PROFILE_DRAWS=1: a timestamp before each draw labelled by its
    // shaders (the profile lists the dearest draws by shader pair).
    if (auto* profiler = GpuProfiler::Get()) {
        static const bool per_draw = bb_env_on("BB_GPU_PROFILE_DRAWS");
        if (per_draw) {
            const u64 key = (check_vs * 0x9E3779B97F4A7C15ull) ^ (check_ps + 0x1234567ull);
            profiler->MarkInPass(key, [&] {
                return fmt::format("draw vs {:016x} ps {:016x}", check_vs, check_ps);
            });
        }
    }
    scheduler.RecordCrumb(crumb, [=](vk::CommandBuffer cmdbuf) {
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipe->Handle());
        if (DynCheck::Enabled()) {
            DynCheck::Draw(cmdbuf, check_viewports, check_scissors, check_vs, check_ps);
        }
        if (is_indexed) {
            cmdbuf.drawIndexed(num_indices, num_instances, 0, s32(first_vertex), first_instance);
        } else {
            cmdbuf.draw(num_indices, num_instances, first_vertex, first_instance);
        }
    });
    // BB_SHADER_V2=verify2: the draw above ran with the v2 modules into the real targets. Copy its
    // result, restore the pre-draw targets, replay the old pipeline and compare; the old result
    // is what the frame keeps.
    if (verify2_draw) {
        Verify2End(pipeline, state, is_indexed, ctx, verify);
    }
    // BB_TRACE_SHADER with BB_GPU_PROFILE: a mark right after the traced vertex shader's draws,
    // so the profile splits their pass into the draw and what follows it unlabeled.
    if (auto* profiler = GpuProfiler::Get()) {
        static const char* traced = bb_env("BB_TRACE_SHADER");
        if (traced && std::strtoull(traced, nullptr, 16) == vs_info.pgm_hash) {
            profiler->Mark(vs_info.pgm_hash ^ 0xAF7E'0000ull, [&] {
                return fmt::format("after the draw of vs {:016x}", vs_info.pgm_hash);
            });
        }
    }
    // bbport: the game's AO is drawn (either path); VBAO overwrites its target (docs/vbao.md).
    if (ps_info && Vbao::AoShader(ps_info->pgm_hash)) {
        // The G-buffer normals the game's SSAO reads (its texture 1): the normal-map detail.
        VideoCore::ImageId normals{};
        if (ps_info->images.size() > 1) {
            const auto& res = ps_info->images[1];
            const auto& entry = CachedImageDescEntry(res.GetSharp(*ps_info), res);
            if (texture_cache.HoldsRangeGeneration(entry.found_generation,
                                                   entry.desc.info.guest_address,
                                                   entry.desc.info.guest_size)) {
                normals = entry.found_id;
            }
        }
        vbao->OnAoPass(ctx.cb_descs[0].first, normals, upscaler->Accumulating());
    }
    if (FrameCapture::Active()) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        // The frame picker replays the draw with the game's depth (EQUAL, no write): a fragment
        // owns the pixel only if its depth equals what the real draw left there, so a pass with
        // the depth test off (post, HUD) cannot win and a surface hidden behind another fails.
        // The depth write is not required (a prepass may have written it and the colour pass tests
        // without writing); a draw whose visible fragments do not match the stored depth (drawn
        // before it was written) gets no ID. The ID target is 1080p and single sampled like the
        // picked pass (the replay shares its depth attachment). Display-buffer passes are kept:
        // Bloodborne renders its scene into the VideoOut buffers.
        const auto& gkey = pipeline->GetGraphicsKey();
        const bool pickable =
            state.num_color_attachments > 0 && state.num_layers == 1 &&
            state.depth_stencil_attachment.has_depth && gkey.depth_samples == 1 &&
            state.width == FrameCapture::PickTargetWidth &&
            state.height == FrameCapture::PickTargetHeight && regs.depth_control.depth_enable;
        // BB_PICK_DEBUG=1: one line per distinct draw state of each pick capture, so the frame's
        // pass layout is visible without flooding the log.
        static const bool pick_debug = bb_env_on("BB_PICK_DEBUG");
        static u64 pick_seen = 0;
        static u32 pick_states = 0;
        if (!FrameCapture::PickRecording()) {
            pick_seen = 0;
            pick_states = 0;
        } else if (pick_debug && pick_states < 64) {
            const u64 signature =
                (u64(state.width) << 32) | (u64(state.height) << 16) |
                (u64(state.num_color_attachments) << 12) | (u64(state.num_layers) << 8) |
                (u64(state.depth_stencil_attachment.has_depth) << 7) |
                (u64(gkey.depth_samples) << 5) | (u64(display_pass) << 4) |
                (u64(regs.depth_control.depth_enable) << 3) |
                (u64(regs.depth_control.depth_write_enable) << 2) | u64(pickable);
            if (signature != pick_seen) {
                pick_seen = signature;
                ++pick_states;
                std::printf("Frame picker: state display %d colours %u layers %u %ux%u depth %d "
                            "samples %u z %d zw %d pickable %d vs %016llx idx %u\n",
                            int(display_pass), state.num_color_attachments, state.num_layers,
                            state.width, state.height,
                            int(state.depth_stencil_attachment.has_depth), gkey.depth_samples,
                            int(regs.depth_control.depth_enable),
                            int(regs.depth_control.depth_write_enable), int(pickable),
                            static_cast<unsigned long long>(vs_info.pgm_hash), num_indices);
            }
        }
        const u32 pick_id =
            FrameCapture::Draw(debug_key, std::hash<GraphicsPipelineKey>{}(gkey),
                               vs_info.pgm_hash, ps ? ps->pgm_hash : 0, num_indices,
                               num_instances, first_vertex, first_instance, pickable);
        if (pick_id != 0) {
            RecordPickDraw(pipeline, state, is_indexed, num_indices, num_instances, first_vertex,
                           first_instance, pick_id);
        }
        if (const auto& bc = regs.blend_control[0]; bc.enable && regs.color_buffers[0]) {
            char note[128];
            std::snprintf(note, sizeof(note), "\n  blend ps %08x idx %u: src %u dst %u func %u z %u%u",
                          u32(ps ? ps->pgm_hash : 0), num_indices, u32(bc.color_src_factor),
                          u32(bc.color_dst_factor), u32(bc.color_func),
                          u32(regs.depth_control.depth_enable),
                          u32(regs.depth_control.depth_write_enable));
            FrameCapture::Note(note);
        }
        // Shadow maps and clears: where the draw lands in its depth target and how it clears.
        if (ctx.db_desc.first && (texture_cache.GetImage(ctx.db_desc.first).info.size.width >= 2048 ||
                              regs.depth_render_control.depth_clear_enable ||
                              regs.depth_render_control.stencil_clear_enable)) {
            const auto& vp = regs.viewports[0];
            const auto rect = ClearDrawRect(16384, 16384);
            char note[320];
            std::snprintf(note, sizeof(note),
                          "\n  depth draw idx %u: vp off %g,%g scale %g,%g z %g+%g rect %d,%d %ux%u "
                          "dclr %u sclr %u load-clear %u htile %#llx slice %u func %u "
                          "z %u%u clip-off %u",
                          num_indices, vp.xoffset, vp.yoffset, vp.xscale, vp.yscale, vp.zoffset,
                          vp.zscale, rect.offset.x, rect.offset.y, rect.extent.width,
                          rect.extent.height, u32(regs.depth_render_control.depth_clear_enable),
                          u32(regs.depth_render_control.stencil_clear_enable),
                          u32(state.depth_stencil_attachment.depth_clear),
                          (unsigned long long)regs.depth_htile_data_base.GetAddress(),
                          u32(ctx.db_desc.second.view_info.range.base.layer),
                          u32(regs.depth_control.depth_func),
                          u32(regs.depth_control.depth_enable),
                          u32(regs.depth_control.depth_write_enable),
                          u32(regs.IsClipDisabled()));
            FrameCapture::Note(note);
        }
    }

    static const bool watch = bb_env_on("BB_DRAW_WATCH");
    if (watch) {
        WatchDraw(pipeline, state, ctx);
    }

    BB_SECTION(Kick);
    ResetBindings(false, ctx);
    scheduler.KickRecording();
}

void Rasterizer::NoteUpscalerDraw(const GraphicsPipeline* pipeline,
                                 const DrawBindingContext& ctx) {
    // Single-target passes: the upscaler looks for the scene's and the UI's (UiComposition).
    if (upscaler->Enabled() && std::popcount(pipeline->GetGraphicsKey().mrt_mask) == 1) {
        const auto& viewport = Regs().viewports[0];
        upscaler->OnDraw(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                         ctx.cb_descs[0].first, ctx.db_desc.first,
                         UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2));
    }
}

void Rasterizer::ScaleToTarget(const GraphicsPipeline* pipeline, DrawBindingContext& ctx) {
    UiEdgeStretch(pipeline, ctx);
    // Screen-space (clip disabled) draws into the upscaler's output-size images.
    ctx.push_data.xscale *= target_scale[0];
    ctx.push_data.xoffset *= target_scale[0];
    ctx.push_data.yscale *= target_scale[1];
    ctx.push_data.yoffset *= target_scale[1];
}

void Rasterizer::CutPendingPassBefore(const RenderState& state) {
    if (!scheduler.PendingPassCut() || !scheduler.WillBeginRendering(state)) {
        return;
    }
    scheduler.EndRendering();
    scheduler.CutPendingSegmentBeforePass();
}

void Rasterizer::BeginDraw(const GraphicsPipeline* pipeline, const RenderState& state,
                           bool is_indexed, bool jitter_eligible, DrawBindingContext& ctx,
                           const VerifyDraw* verify) {
    // BB_DRAW_SPLIT=verify: this is the record phase; everything before it (BindResources,
    // BeginRendering, the vertex/index resolves, ScaleToTarget, the motion parameters) is
    // preparation and may fill the context. The record phase must only read it. The snapshot
    // and the check are out of line: when the split is not being verified, the record path
    // pays one predictable branch.
    const bool split_verify = draw_split_verify;
    if (split_verify) {
        CaptureDrawSplit(ctx);
    }
    draw_jitter = {};
    // BB_INF_TAA_JITTER: the scene's sub-pixel shift is a viewport offset, not a changed
    // projection matrix. It moves every rasterized draw by the same fraction of a pixel, whether
    // its vertex shader builds clip.xy from the camera constant buffer or from a per-instance
    // MVP that already contains the camera; the depth prepass and the G-buffer therefore land on
    // the same pixel grid. Stage A marked the scene draws; the packet carries the frame's phase.
    const bool stage_b = DrawPipe::OnStageB();
    const u32 jitter_phase = stage_b ? packet_jitter_phase : inf_jitter_phase;
    const bool scene_draw = stage_b ? packet_jitter_scene != 0 : jitter_scene_draw;

    if (scene_draw && inf_taa_fsr && inf_taa_fsr->SceneJitterEnabled()) {
        draw_jitter = inf_taa_fsr->JitterForPhase(jitter_phase);
    } else if (jitter_eligible && upscaler->Enabled() && ctx.db_desc.first &&
               ctx.db_desc.first == camera_motion->Depth()) {
        // The generic upscaler's sub-pixel jitter, for geometry drawn with the scene depth.
        draw_jitter = upscaler->Jitter();
    }
    // BB_SHADER_V2=verify2: the pass's clears were stored when it began; the snapshot and the
    // replay must not clear again. The caller's `state` still carries them for its own uses.
    const bool verify2 = verify != nullptr && ShaderV2::Verify2();
    // The cleared copy only exists for verify2: a 300-byte copy per draw for nothing was ~1 %
    // of the draw thread.
    RenderState verify_state;
    const RenderState* draw_state_ptr = &state;
    if (verify2) {
        verify_state = state;
        for (u32 i = 0; i < verify_state.num_color_attachments; ++i) {
            verify_state.color_attachments[i].is_clear = 0;
        }
        verify_state.depth_stencil_attachment.depth_clear = false;
        verify_state.depth_stencil_attachment.stencil_clear = false;
        draw_state_ptr = &verify_state;
    }
    const RenderState& draw_state = *draw_state_ptr;
    // BB_SHADER_V2=verify: the same draw with the old modules and with the v2 pair into scratch
    // targets, compared after a finish. Before this draw's own state is recorded: the finish
    // starts a new command buffer, so the vertex binds and the pass are recorded again below.
    // verify2: snapshot the real pass's targets here (after its clears, before the v2 draw) and
    // reopen the pass without clears; the draw below is the real one.
    if (verify != nullptr) {
        if (verify2) {
            Verify2Begin(pipeline, state, is_indexed, ctx, *verify);
        } else {
            VerifyV2Draw(pipeline, state, is_indexed, ctx, *verify);
        }
    }
    // A new render pass sets its viewports and scissors again, even when the state tracker has
    // them already: single frames were drawn with the 960x540 viewport of the passes before (the
    // final picture in the top-left quarter, black around it; docs/Flicker_video_2026-10-17.ru.md).
    // BB_DYNAMIC_STATE_ALWAYS=1 (diagnostics): all dynamic state again at every draw.
    static const bool dynamic_always = bb_env_on("BB_DYNAMIC_STATE_ALWAYS");
    const bool pass_starts = scheduler.WillBeginRendering(draw_state);
    if (pass_starts && scheduler.PendingPassCut()) {
        // BB_PASS_MT: the deferred segment cut must happen at the pass boundary but before this
        // draw's dynamic state is recorded, or the new segment's first draws have none
        // (validation VUID 04876...). EndRendering first: a cut inside an open pass would end the
        // command buffer with the pass still open.
        scheduler.EndRendering();
        scheduler.CutPendingSegmentBeforePass();
        // A cut that became pending after the draw's vertex/index commands were recorded leaves
        // them in the previous segment; record them again in the new one.
        EmitVertexBuffers(ctx);
        if (is_indexed) {
            EmitIndexBuffer(ctx);
        }
    }
    if (dynamic_always) {
        scheduler.GetDynamicState().Invalidate();
    } else if (pass_starts) {
        scheduler.GetDynamicState().InvalidateViewports();
    }
    UpdateDynamicState(pipeline, is_indexed, ctx);
    // BB_DISPLAY_WATCH=1 (diagnostics): every draw into a display buffer, with its sizes and state.
    static const bool display_watch = bb_env("BB_DISPLAY_WATCH") != nullptr;
    // BB_DISPLAY_WATCH_TARGET=addr: also every draw into that color target.
    static const VAddr watch_target = [] {
        const char* env = bb_env("BB_DISPLAY_WATCH_TARGET");
        return env ? VAddr(std::strtoull(env, nullptr, 16)) : VAddr{0};
    }();
    if (display_watch && Regs().color_buffers[0] &&
        (FrameCapture::IsDisplayBuffer(Regs().color_buffers[0].Address()) ||
         Regs().color_buffers[0].Address() == watch_target)) {
        const auto& rvp = Regs().viewports[0];
        std::printf("Display watch regs: vp0 %g %g %g %g vte %#x jitter %g,%g new pass %d\n", rvp.xscale,
                    rvp.xoffset, rvp.yscale, rvp.yoffset, std::bit_cast<u32>(Regs().viewport_control),
                    draw_jitter[0], draw_jitter[1], int(scheduler.WillBeginRendering(draw_state)));
        const auto& ds = scheduler.GetDynamicState();
        const auto& vps = ds.CurrentViewports();
        const auto& scs = ds.CurrentScissors();
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        const auto& image = texture_cache.GetImage(ctx.cb_descs[0].first).info;
        std::printf("Display watch: gpu frame %llu flips %llu vs %08x ps %08x pass %ux%u image %ux%u scale %g,%g "
                    "vp %g,%g %gx%g sc %d,%d %ux%u clipoff %d push %g,%g,%g,%g\n",
                    (unsigned long long)BbStats::gpu_frames.load(std::memory_order_relaxed),
                    (unsigned long long)FrameCapture::Flips(),
                    u32(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash), u32(ps ? ps->pgm_hash : 0),
                    draw_state.width, draw_state.height, image.size.width, image.size.height, target_scale[0],
                    target_scale[1], vps.empty() ? 0.f : vps[0].x, vps.empty() ? 0.f : vps[0].y,
                    vps.empty() ? 0.f : vps[0].width, vps.empty() ? 0.f : vps[0].height,
                    scs.empty() ? 0 : scs[0].offset.x, scs.empty() ? 0 : scs[0].offset.y,
                    scs.empty() ? 0u : scs[0].extent.width, scs.empty() ? 0u : scs[0].extent.height,
                    int(Regs().IsClipDisabled()), ctx.push_data.xscale, ctx.push_data.xoffset,
                    ctx.push_data.yscale, ctx.push_data.yoffset);
    }
    MarkPass(pipeline, draw_state, ctx);
    const bool pass_begins = scheduler.WillBeginRendering(draw_state);
    if (occlusion) {
        occlusion->SetPassScale(target_scale[0] * target_scale[1]); // samples at the game's size
    }
    if (PassMt::Enabled()) {
        PassMt::NoteGeneration(PassGeneration());
    }
    scheduler.BeginRendering(draw_state);
    if (pass_begins) {
        // A new render pass resolves its attachments and layouts: a memo captured in the old
        // one must not be replayed into it.
        V2SetSkip::Invalidate();
    }
    // BB_GPU_PROFILE_DRAWS=1: the pass's beginning (what its boundary recorded, its load ops) apart
    // from its draws.
    if (auto* profiler = GpuProfiler::Get(); profiler && pass_begins) {
        static const bool per_draw = bb_env_on("BB_GPU_PROFILE_DRAWS");
        if (per_draw) {
            profiler->MarkInPass(0xB361'0000ull, [] { return std::string{"(a pass begun: boundary, load ops)"}; });
        }
    }
    // Push constants after the pass begins: beginning it may record the occlusion results' compute
    // dispatch (OcclusionQueries::Suspend), and the driver keeps one set of push constants for
    // compute and graphics. Its 8 bytes over xoffset/yoffset drew single frames shifted by half the
    // screen (docs/Flicker_2026-10-18.ru.md).
    RecordDrawBindings(*pipeline, ctx);
    if (split_verify) {
        CheckDrawSplit(ctx);
    }
}

void Rasterizer::NoteCopyIntoMemory(VAddr address, u64 size) {
    if (size == 0 || !OnStageA()) {
        return;
    }
    copies_into_memory[num_copies_into_memory++ % copies_into_memory.size()] = {address,
                                                                               address + size};
    if (num_copies_into_memory % copies_into_memory.size() == 0) {
        // Once around the ring: the bounds of the copies kept (the ones pushed out no longer).
        copies_begin = ~VAddr{0};
        copies_end = 0;
        for (const auto& copy : copies_into_memory) {
            copies_begin = std::min(copies_begin, copy.begin);
            copies_end = std::max(copies_end, copy.end);
        }
        return;
    }
    copies_begin = std::min(copies_begin, address);
    copies_end = std::max(copies_end, address + size);
}

// Program code the GPU copies into place (DMA in the stream before the draw): this thread decodes
// the draw ahead of the copy and read the code that was there before (another program: a
// character's vertices stretched into streaks in another game; or zeros). Code under a copy noted
// since the GPU last ran everything: everything before it runs first. Rare (shader uploads); the
// last 64 copies are kept (a game copies far more a frame: a wait for each program check after
// the ring filled cost a quarter of this thread).
void Rasterizer::SyncProgramWrites(VAddr address, u64 size) {
    if (address + size <= copies_begin || address >= copies_end || !OnStageA()) {
        return;
    }
    bool overlaps = false;
    const u32 kept = std::min<u32>(num_copies_into_memory, u32(copies_into_memory.size()));
    for (u32 i = 0; !overlaps && i < kept; ++i) {
        const auto& copy = copies_into_memory[i];
        overlaps = copy.begin < address + size && address < copy.end;
    }
    if (!overlaps) {
        return;
    }
    DrainDrawPipe();
    Finish();
    num_copies_into_memory = 0;
    copies_begin = ~VAddr{0};
    copies_end = 0;
}

void Rasterizer::DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 stride,
                              u32 max_count, VAddr count_address, u16 vertex_sgpr_offset,
                              u16 instance_sgpr_offset) {
    // bbport: like direct draws, handed to the recording thread after the pipeline selection
    // (else the GPU thread waited here for a whole frame of queued draws).
    const bool pipelined = UseDrawPipe() && FilterDrawPasses() &&
                           !BbToggle::Disabled(BbToggle::PipelinedIndirectDraws);
    if (!pipelined) {
        DrainDrawPipe();
        scheduler.PopPendingOperations();
        if (!FilterDraw()) {
            return;
        }
    }

    const DrawIndirectParams params = {
        .vertex_sgpr_offset = vertex_sgpr_offset,
        .instance_sgpr_offset = instance_sgpr_offset,
    };
    indirect_params = params;
    const GraphicsPipeline* pipeline = pipeline_cache.GetGraphicsPipeline(params, nullptr, true);
    if (!pipeline) {
        return;
    }
    if (pipeline->V2Stages() != 0) {
        BbStats::v2_draws.fetch_add(1, std::memory_order_relaxed);
    }
    const IndirectDraw indirect = {arg_address + offset, count_address, stride, max_count};
    if (pipelined) {
        PostDraw(pipeline, nullptr, is_indexed, 0, nullptr, &indirect);
        return;
    }
    DrawIndirectRecord(pipeline, is_indexed, indirect);
}

void Rasterizer::DrawIndirectRecord(const GraphicsPipeline* pipeline, bool is_indexed,
                                    const IndirectDraw& indirect) {
    auto& ctx = draw_bindings;
    const bool split_verify = draw_split_verify;
    ++work_after_early;
    ++work_total;
    buffer_cache.NewPacket();
    if (V2Series::CensusEnabled()) {
        V2Series::NoteOther();
    }
    if (DrawPipe::OnStageB()) {
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
    }
    if (IsNoopDraw(Regs(), pipeline)) {
        return;
    }
    // BB_SHADER_V2=verify2: an already compared pair runs the old pipeline only.
    const bool verify2_candidate = ShaderV2::Verify2() && v2_real_verify != nullptr &&
                                   pipeline->V2Stages() != 0;
    if (verify2_candidate) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        const u64 vs_hash = pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash;
        const u64 ps_hash = ps != nullptr ? ps->pgm_hash : 0;
        if (const GraphicsPipeline* old = Verify2OldGraphics(pipeline, indirect_params, true);
            old != nullptr && v2_real_verify->DrawDone(vs_hash, ps_hash)) {
            pipeline = old;
        }
    }
    const VAddr count_address = indirect.count;
    const u32 stride = indirect.stride;
    const u32 max_count = indirect.max_count;

    // Indirect arguments may be GPU-written: leave these draws on camera fallback.
    motion_draw = false;
    motion_geometry = 0;
    const size_t prepared_before = split_verify ? scheduler.CurrentRecordBytes() : 0;
    PrepareRenderState(pipeline, ctx);
    NoteUpscalerDraw(pipeline, ctx);
    // Without the draw pipe this thread classifies the draw as DrawRecord does; otherwise the
    // packet's stage-A flag is used by BeginDraw.
    if (!DrawPipe::OnStageB()) {
        UpdateJitterPass(pipeline);
    }
    if (!BindResources(pipeline, ctx)) {
        return;
    }
    if (split_verify && scheduler.CurrentRecordBytes() != prepared_before) {
        split_prepare_records.fetch_add(1, std::memory_order_relaxed);
    }
    const auto [buffer, base] =
        buffer_cache.ObtainBuffer(indirect.args, stride * max_count, false);
    ctx.needs_barrier |= runtime.IsBufferAccessed(buffer, base, stride * max_count);
    // The arguments checked on the GPU first (vk_indirect_guard.h): a dispatch, outside the
    // render pass.
    vk::Buffer checked_args = buffer->Handle();
    u64 checked_offset = base;
    if (IndirectGuard::Enabled()) {
        if (!indirect_guard) {
            indirect_guard = std::make_unique<IndirectGuard>(instance, scheduler);
        }
        if (ctx.needs_barrier) {
            runtime.FlushBarriers();
            ctx.needs_barrier = false;
        }
        V2SetSkip::Invalidate();
        scheduler.EndRendering();
        std::tie(checked_args, checked_offset) =
            indirect_guard->CheckDrawArgs(*buffer, base, stride, max_count, is_indexed);
    }
    const auto& state = BeginRendering(pipeline, ctx);
    CutPendingPassBefore(state);

    // BB_SHADER_V2=verify2: an unrepresentable pass runs the old pipeline for this draw.
    bool verify2_draw = verify2_candidate && pipeline->V2Stages() != 0;
    if (verify2_draw && !Verify2CanCapture(state, ctx)) {
        if (const GraphicsPipeline* old = Verify2OldGraphics(pipeline, indirect_params, true)) {
            ResetBindings(false, ctx);
            pipeline = old;
            ctx.bind_prepared = nullptr;
            ctx.draw_inputs = {};
            if (!BindResources(pipeline, ctx)) {
                ResetBindings(false, ctx);
                return;
            }
        }
        verify2_draw = false;
    }

    BindVertexBuffers(pipeline, ctx);
    if (is_indexed) {
        BindIndexBuffer(0, ctx);
    }

    const VideoCore::Buffer* count_buffer;
    u64 count_offset;
    if (count_address != 0) {
        std::tie(count_buffer, count_offset) = buffer_cache.ObtainBuffer(count_address, 4, false);
        ctx.needs_barrier |= runtime.IsBufferAccessed(count_buffer, count_offset, 4);
    }

    if (ctx.needs_barrier) {
        runtime.FlushBarriers();
        V2SetSkip::Invalidate();
    }

    ScaleToTarget(pipeline, ctx);
    VerifyDraw verify{};
    const bool verify_draw =
        (ShaderV2::Verify() || verify2_draw) && pipeline->V2Stages() != 0;
    if (verify_draw) {
        verify.indirect = true;
        verify.args = checked_args;
        verify.args_offset = checked_offset;
        verify.stride = stride;
        verify.max_count = max_count;
        verify.counts = count_address != 0 ? count_buffer->Handle() : vk::Buffer{};
        verify.counts_offset = count_address != 0 ? count_offset : 0;
        verify.params = indirect_params;
    }
    BeginDraw(pipeline, state, is_indexed, true, ctx, verify_draw ? &verify : nullptr);

    ASSERT(stride == (is_indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                 : sizeof(VkDrawIndirectCommand)));
    const Pipeline* const pipe = pipeline; // its handle taken where recorded
    const vk::Buffer args = checked_args;
    const u64 args_offset = checked_offset;
    const vk::Buffer counts = count_address != 0 ? count_buffer->Handle() : vk::Buffer{};
    const u64 counts_offset = count_address != 0 ? count_offset : 0;
    const auto* vs_crumb = pipeline->GetStages()[u32(Shader::SwStage::Vertex)];
    const auto* ps_crumb = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    const Breadcrumbs::Crumb crumb{
        .kind = Breadcrumbs::Kind::DrawIndirect,
        .hash = {vs_crumb ? vs_crumb->pgm_hash : 0, ps_crumb ? ps_crumb->pgm_hash : 0},
        .program = {vs_crumb ? vs_crumb->ProgramBase() : 0,
                    ps_crumb ? ps_crumb->ProgramBase() : 0},
        .address = indirect.args,
        .count = {max_count, stride, 0},
    };
    if (auto* profiler = GpuProfiler::Get()) {
        static const bool per_draw = bb_env_on("BB_GPU_PROFILE_DRAWS");
        if (per_draw) {
            const u64 vs = crumb.hash[0], ps = crumb.hash[1];
            const u64 key = (vs * 0x9E3779B97F4A7C15ull) ^ (ps + 0x7654321ull);
            profiler->MarkInPass(key, [&] {
                return fmt::format("indirect draw vs {:016x} ps {:016x} max {}{}", vs, ps, max_count,
                                   counts ? " counted" : "");
            });
        }
    }
    scheduler.RecordCrumb(crumb, [=](vk::CommandBuffer cmdbuf) {
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, pipe->Handle());
        if (is_indexed) {
            if (counts) {
                cmdbuf.drawIndexedIndirectCount(args, args_offset, counts, counts_offset, max_count,
                                                stride);
            } else {
                cmdbuf.drawIndexedIndirect(args, args_offset, max_count, stride);
            }
        } else if (counts) {
            cmdbuf.drawIndirectCount(args, args_offset, counts, counts_offset, max_count, stride);
        } else {
            cmdbuf.drawIndirect(args, args_offset, max_count, stride);
        }
    });
    // BB_SHADER_V2=verify2: compare the real pass (see DrawRecord).
    if (verify2_draw) {
        Verify2End(pipeline, state, is_indexed, ctx, verify);
    }

    ResetBindings(false, ctx);
    scheduler.KickRecording();
}

namespace {
/// BB_TIMELINE: the address FlushCaller events are relative to (symbolized with the binary).
[[gnu::noinline]] void FlushAnchor() {
    asm volatile("");
}
} // namespace

[[gnu::noinline]] u64 Rasterizer::Flush() {
    BB_SECTION(Flush);
    BbTimeline::Note(BbTimeline::FlushCaller, 0,
                     u64(__builtin_return_address(0)) - u64(&FlushAnchor));
    DrainDrawPipe();
    PublishSignals(); // the recording thread's (it is idle here, or this is it)
    last_flush_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                        std::memory_order_relaxed);
    const u64 current_tick = scheduler.CurrentTick();
    SubmitInfo info{};
    scheduler.Flush(info);
    BbTimeline::Note(BbTimeline::VulkanSubmit, current_tick, DrawPipe::OnStageB() ? 1 : 0);
    return current_tick;
}

void Rasterizer::Finish() {
    DrainDrawPipe();
    PublishSignals();
    scheduler.Finish();
}

void Rasterizer::ProcessDeadImagesInOrder() {
    // BB_DEAD_IMAGES_LATE=1: at the frame's end only, as before (to compare).
    static const bool late = bb_env("BB_DEAD_IMAGES_LATE") != nullptr;
    if (late || !buffer_cache.DeadImagesPending()) {
        return;
    }
    const u64 started = BbStats::started_submit_stamp.load(std::memory_order_acquire);
    RunInOrder(
        [](Rasterizer& self, const u8* data) {
            u64 started_stamp;
            std::memcpy(&started_stamp, data, sizeof(started_stamp));
            self.buffer_cache.ProcessDeadImages(started_stamp);
        },
        &started, sizeof(started), BbToggle::PipelinedTasks, false);
}

void Rasterizer::NewGuestWorkInOrder() {
    // The copies of the guest submission before it serve no draw of this one (the game may have
    // written the data again in between).
    // (Live toggles: always, so copies made before a switch-off never serve after a switch-on.)
    static const bool may_copy = bb_env_on("BB_HOT_VERTEX_COPY") ||
                                 bb_env_on("BB_VERTEX_READ_COPY") || bb_env("BB_TOGGLE_FILE");
    if (!may_copy) {
        return;
    }
    RunInOrder([](Rasterizer& self, const u8*) { self.buffer_cache.ClearHotCopies(); }, nullptr, 0,
               BbToggle::PipelinedTasks, false);
}

void Rasterizer::OnSubmit(u64 started_stamp) {
    BB_SECTION(SubmitOn);
    DrainDrawPipe();
    if (fault_process_pending) {
        fault_process_pending = false;
        buffer_cache.ProcessFaultBuffer();
    }
    texture_cache.ProcessDownloadImages();
    {
        BB_SECTION(DeadImages);
        buffer_cache.ProcessDeadImages(started_stamp);
    }
    texture_cache.RunGarbageCollector();
    runtime.TickFrame();
}

void Rasterizer::MarkPass(const GraphicsPipeline* pipeline, const RenderState& state,
                         const DrawBindingContext& ctx) {
    auto* profiler = GpuProfiler::Get();
    if (!profiler || !scheduler.WillBeginRendering(state)) {
        return;
    }
    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    std::array<u64, Gcn::NUM_COLOR_BUFFERS + 6> parts{};
    parts[0] = state.width | u64(state.height) << 32;
    parts[1] = vs.pgm_hash;
    parts[2] = ps ? ps->pgm_hash : 0;
    parts[3] = ctx.db_desc.first ? u64(texture_cache.GetImage(ctx.db_desc.first).info.pixel_format) : 0;
    for (u32 cb = 0; cb < state.num_color_attachments && cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
        parts[4 + cb] = ctx.cb_descs[cb].first
                            ? u64(texture_cache.GetImage(ctx.cb_descs[cb].first).info.pixel_format) + 1
                            : 0;
    }
    const u64 key = XXH3_64bits(parts.data(), sizeof(parts));
    profiler->Mark(key, [&] {
        std::string targets;
        for (u32 cb = 0; cb < state.num_color_attachments; ++cb) {
            targets += ctx.cb_descs[cb].first
                           ? vk::to_string(texture_cache.GetImage(ctx.cb_descs[cb].first).info.pixel_format)
                           : std::string{"-"};
            targets += ' ';
        }
        return fmt::format("pass {}x{} [{}] depth {} vs {:016x} ps {:016x}", state.width,
                           state.height, targets,
                           ctx.db_desc.first ? vk::to_string(
                                               texture_cache.GetImage(ctx.db_desc.first).info.pixel_format)
                                         : std::string{"-"},
                           vs.pgm_hash, ps ? ps->pgm_hash : 0);
    });
}

void Rasterizer::NoteFrameStart() {
    const u64 frame = BbStats::gpu_frames.fetch_add(1, std::memory_order_relaxed) + 1;
    BbMem::WriterCensus::OnFrame(frame);
    // BB_BUFFER_STATS=1: how many earlier frames the GPU has not finished when the GPU thread
    // starts a frame — the lag that decides whether guest memory can be read in place.
    static const bool stats = bb_env_on("BB_BUFFER_STATS");
    if (!stats) {
        return;
    }
    static std::array<u64, 16> frame_ticks{};
    static std::array<u64, 17> lag_histogram{};
    u32 lag = 0;
    for (u32 back = 1; back < frame_ticks.size() && back < frame; ++back) {
        const u64 tick = frame_ticks[(frame - back) % frame_ticks.size()];
        if (tick && !scheduler.IsFree(tick)) {
            lag = back;
        }
    }
    ++lag_histogram[lag];
    frame_ticks[frame % frame_ticks.size()] = scheduler.CurrentTick();
    if (frame % 600 == 0) {
        std::printf("GPU lag at frame start (frames not finished: count):");
        for (u32 i = 0; i < lag_histogram.size(); ++i) {
            if (lag_histogram[i]) {
                std::printf(" %u:%llu", i, static_cast<unsigned long long>(lag_histogram[i]));
            }
        }
        std::printf("\n");
        lag_histogram = {};
    }
}

} // namespace Vulkan
