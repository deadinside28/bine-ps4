// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport render: the Rasterizer's census and diagnostics: draw and v2-series censuses, the
// breadcrumb reads of a draw, the no-op and vertex-in-place checks, the frame-start lag census,
// the GPU profiler's pass marks and the flush anchor. Extracted from rasterizer.cpp; DrawRecord
// and the recording phase (raster_indirect.cpp) are their only callers.

#include <array>
#include <atomic>
#include <cstdio>
#include <span>
#include <string>
#include <unordered_set>

#include "memory/writer_census.h"
#include "render/raster_internal.h"
#include "render/shader_v2.h"
#include "render/v2_series.h"

namespace Vulkan {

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
void NoteCrumbReads(Breadcrumbs::Crumb& crumb, const GraphicsPipeline* pipeline,
                    const Gcn::Regs& regs, bool is_indexed, u32 index_offset) {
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
        const s32 limit = std::bit_width(key.mrt_mask);
        for (s32 slot = 0; slot < limit; ++slot) {
            const bool active = (key.mrt_mask & (1u << slot)) != 0;
            if (active && regs.color_target_mask.GetMask(slot) && regs.color_buffers[slot]) {
                return false;
            }
        }
    }
    const bool depth_active = regs.depth_control.depth_enable && regs.depth_buffer.DepthValid();
    const bool stencil_active =
        regs.depth_control.stencil_enable && regs.depth_buffer.StencilValid();
    if (depth_active || stencil_active) {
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
    for (const auto& [base, stride, size] : W().in_place_streams) {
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
    pipeline_cache.DrainGplRetired(frame);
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


static bool EarlyRetire() {
    static const bool on = [] {
        const char* env = bb_env("BB_FG_EARLY_RETIRE");
        return !env || env[0] != '0';
    }();
    return on;
}

void Rasterizer::NoteFrameEndTask(u64 frame) {
    FlushPost(); // BB_POST_THREAD: after the draws queued for packing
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
/// BB_TIMELINE: the address FlushCaller events are relative to (symbolized with the binary).
[[gnu::noinline]] void FlushAnchor() {
    asm volatile("");
}
} // namespace

u64 FlushAnchorOffset() {
    return u64(&FlushAnchor);
}

} // namespace Vulkan
