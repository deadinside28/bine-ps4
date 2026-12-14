// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the pass pool's light recorder (plan 2b-2b, slice S1). See pass_light.h. The savings are
// the per-draw V2Ready admission/publication checks and, per pool pass, the render-target lookup
// and the pass beginning: a certified pass resolves its targets once (the pool cut is the target
// registers, so they cannot change inside it) and every Ready draw after that only re-marks them.
#include "render/pass_light.h"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vulkan/vulkan_format_traits.hpp>

#include "gcn/regs.h"
#include "gnm_lib/bbport_gnm_objects.h"
#include "render/vk_frame_capture.h"
#include "render/pass_pool.h"
#include "render/raster_internal.h"
#include "render/rasterizer.h"
#include "render/v2_ready.h"
#include "render/v2_ready_cpu.h"
#include "render/vk_draw_pipe.h"
#include "shim/bb_env.h"
#include "textures/texture_cache.h"

namespace Vulkan::PassLight {

namespace {

enum class Mode : u8 { Off, Shadow, Light, Mixed };

Mode GetMode() {
    static const Mode mode = [] {
        const char* value = bb_env("BB_PASS_LIGHT");
        if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) {
            return Mode::Off;
        }
        if (std::strcmp(value, "shadow") == 0) {
            return Mode::Shadow;
        }
        if (std::strcmp(value, "mixed") == 0) {
            return Mode::Mixed;
        }
        return value[0] == '1' ? Mode::Light : Mode::Off;
    }();
    return mode;
}

struct Counters {
    std::atomic<u64> draws{0};
    std::atomic<u64> light{0};
    std::atomic<u64> passes{0};
    std::atomic<u64> whole_passes{0};
    std::atomic<u64> mixed_passes{0};
    std::array<std::atomic<u64>, std::size_t(Refusal::Count)> refusals{};
    std::atomic<u64> light_ticks{0}, light_samples{0};
    std::atomic<u64> normal_ticks{0}, normal_samples{0};
    /// BB_PASS_LIGHT_STATS=1: the light draw's phases (Stat) and the draws they cover.
    std::array<std::atomic<u64>, std::size_t(Stat::Count)> stat_ticks{};
    std::atomic<u64> stat_draws{0};
    /// BB_PASS_LIGHT_VERTEX=memo: the same-V# fast path's share.
    std::atomic<u64> vertex_memo_hits{0};
    std::atomic<u64> vertex_memo_misses{0};
    /// Report() runs on every lane: the window is taken by one loser-free compare-exchange.
    std::atomic<u64> window_ns{0};
};

Counters counters;

const char* StatNames[] = {"targets", "vertex", "index", "pushes", "dyn emit"};
static_assert(std::size(StatNames) == std::size_t(Stat::Count));

u64 NowNs() {
    return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count());
}

const char* RefusalNames[] = {
    "light", "off", "shadow", "not a pool worker", "pass not whole Ready", "no pipeline",
    "not Ready", "motion", "display", "zero count", "V2Ready unavailable", "scene mip bias",
    "pending work", "epoch", "RecordAllowed",
};
static_assert(std::size(RefusalNames) == std::size_t(Refusal::Count));

/// The render targets and the beginning of the pool pass this worker is recording.
struct PassState {
    bool valid = false;
    u64 signature = 0;
    u64 generation = 0;
    u64 memo_epoch = 0;
    RenderState state{};
    std::array<Gcn::CbDbExtent, Gcn::NUM_COLOR_BUFFERS> cb_extent{};
    Gcn::CbDbExtent db_extent{};
    std::array<VideoCore::ImageId, Gcn::NUM_COLOR_BUFFERS> cb_ids{};
    std::array<VideoCore::TextureCache::ImageDesc, Gcn::NUM_COLOR_BUFFERS> cb_descs{};
    VideoCore::ImageId db_id{};
    VideoCore::TextureCache::ImageDesc db_desc{};
    u32 scene_size = 0;
    bool feedback_loop = false;
    /// The pipeline facts BeginRendering's signature also carries: a pool pass may cut only on
    /// target registers, so its draws can use different fragment exports or sample counts. A
    /// light draw with more MRTs would write into a pass begun with fewer attachments.
    u32 mrt_mask = 0;
    u8 num_samples = 0;
    std::array<u8, Gcn::NUM_COLOR_BUFFERS> color_samples{};
    /// The captured draw wrote the depth (or its stencil): light draws re-mark the target as
    /// written only then, as ResolveTargetsFull does.
    bool db_written = false;
    /// The rest of what the depth target lookup reads (DB_DEPTH_CONTROL, DB_DEPTH_VIEW and the
    /// htile surface): a draw that toggles them in the same pool pass would otherwise reuse the
    /// first draw's depth binding (depth off then on, another slice or aspect).
    Gcn::DepthControl depth_control{};
    Gcn::DepthView depth_view{};
    VAddr depth_htile = 0;
};

struct Tls {
    bool open = false;
    bool certified = true;
    bool active = false;
    bool had_normal = false;
    u64 light_draws = 0;
    PassState pass_state;
};

thread_local Tls tls;

/// The captured depth description must still describe a depth view: a colour format there makes
/// RADV divide by zero (its binning reads the depth bytes per pixel).
bool DescribesDepth(const VideoCore::TextureCache::ImageDesc& bine_desc) {
    return bine_desc.type == VideoCore::TextureCache::BindingType::DepthTarget &&
           (vk::hasDepthComponent(bine_desc.view_info.format) ||
            vk::hasStencilComponent(bine_desc.view_info.format));
}

/// BB_PASS_LIGHT_STATS=1: the light draw's phase counters cost nothing otherwise.
bool StatsWanted() {
    static const bool on = bb_env_on("BB_PASS_LIGHT_STATS");
    return on;
}

void Report() {
    // Every lane calls this: only the lane that moves the window prints (the counters it reads
    // are atomic). Lanes that lose the exchange do not touch the window.
    const u64 now = NowNs();
    u64 last = counters.window_ns.load(std::memory_order_relaxed);
    if (last != 0 && now - last < 10'000'000'000ull) {
        return;
    }
    if (!counters.window_ns.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
        return;
    }
    const u64 draws = counters.draws.exchange(0);
    if (draws == 0) {
        return;
    }
    const u64 light = counters.light.exchange(0);
    std::printf("Pass light (%s): %llu draws judged, %llu light (%.1f%%), %llu passes, %llu whole "
                "Ready, %llu partly;",
                GetMode() == Mode::Shadow ? "shadow"
                : GetMode() == Mode::Mixed ? "mixed"
                                           : "light",
                (unsigned long long)draws, (unsigned long long)light,
                100.0 * double(light) / double(draws), (unsigned long long)counters.passes.exchange(0),
                (unsigned long long)counters.whole_passes.exchange(0),
                (unsigned long long)counters.mixed_passes.exchange(0));
    for (std::size_t i = 1; i < std::size(RefusalNames); ++i) {
        if (const u64 count = counters.refusals[i].exchange(0); count != 0) {
            std::printf(" %s %llu;", RefusalNames[i], (unsigned long long)count);
        }
    }
    const u64 light_ticks = counters.light_ticks.exchange(0);
    const u64 light_samples = counters.light_samples.exchange(0);
    const u64 normal_ticks = counters.normal_ticks.exchange(0);
    const u64 normal_samples = counters.normal_samples.exchange(0);
    const double hz = double(V2Ready::TscHz());
    if (hz > 0.0 && (light_samples != 0 || normal_samples != 0)) {
        std::printf(" light %.3f us/draw (%llu), ordinary %.3f us/draw (%llu);",
                    1e6 * double(light_ticks) / hz / double(light_samples ? light_samples : 1),
                    (unsigned long long)light_samples,
                    1e6 * double(normal_ticks) / hz / double(normal_samples ? normal_samples : 1),
                    (unsigned long long)normal_samples);
    }
    if (StatsWanted()) {
        const u64 samples = counters.stat_draws.exchange(0);
        if (hz > 0.0 && samples != 0) {
            std::printf(" light phases ns/draw (%llu):", (unsigned long long)samples);
            for (std::size_t i = 0; i < std::size(StatNames); ++i) {
                const u64 ticks = counters.stat_ticks[i].exchange(0);
                std::printf(" %s %.0f", StatNames[i], 1e9 * double(ticks) / hz / double(samples));
            }
            std::printf(";");
        }
    }
    if (VertexMemo()) {
        const u64 hits = counters.vertex_memo_hits.exchange(0);
        const u64 misses = counters.vertex_memo_misses.exchange(0);
        if (hits + misses != 0) {
            std::printf(" vertex memo %llu hits of %llu (%.1f%%);", (unsigned long long)hits,
                        (unsigned long long)(hits + misses),
                        100.0 * double(hits) / double(hits + misses));
        }
    }
    std::printf("\n");
}

} // namespace

bool Enabled() {
    const Mode mode = GetMode();
    return mode == Mode::Light || mode == Mode::Mixed;
}

bool Shadow() {
    return GetMode() == Mode::Shadow;
}

bool Mixed() {
    return GetMode() == Mode::Mixed;
}

bool VertexMemo() {
    static const bool on = [] {
        const char* value = bb_env("BB_PASS_LIGHT_VERTEX");
        return value != nullptr && std::strcmp(value, "memo") == 0;
    }();
    return on;
}

bool VertexPull() {
    static const bool on = [] {
        const char* value = bb_env("BB_PASS_LIGHT_VERTEX");
        return value != nullptr && std::strcmp(value, "pull") == 0;
    }();
    return on;
}

bool Stats() {
    return StatsWanted();
}

StatsScope::StatsScope(Stat stat_) noexcept
    : start{StatsWanted() && Active() ? __rdtsc() : 0}, stat{stat_} {}

StatsScope::~StatsScope() {
    if (start != 0) {
        counters.stat_ticks[std::size_t(stat)].fetch_add(__rdtsc() - start,
                                                         std::memory_order_relaxed);
    }
}

void NoteVertexMemo(bool hit) {
    (hit ? counters.vertex_memo_hits : counters.vertex_memo_misses)
        .fetch_add(1, std::memory_order_relaxed);
}

Refusal Decide(bool off, bool shadow, bool mixed, bool pool_worker, bool pass_open,
               bool pass_certified, bool pipeline_ready, bool motion, bool display, bool zero_count,
               bool available, bool mip_bias, bool pending, bool epoch_ok,
               bool record_allowed) noexcept {
    if (off) {
        return Refusal::Off;
    }
    if (!pool_worker) {
        return Refusal::NotPool;
    }
    if (!pass_open) {
        return Refusal::NotPool;
    }
    // =1: only a pass every draw of which was Ready so far, and this draw keeps it so.
    if (!mixed && !pass_certified) {
        return Refusal::PassMixed;
    }
    if (!pipeline_ready) {
        return Refusal::NoPipeline;
    }
    if (motion) {
        return Refusal::Motion;
    }
    if (display) {
        return Refusal::Display;
    }
    if (zero_count) {
        return Refusal::ZeroCount;
    }
    if (!available) {
        return Refusal::Unavailable;
    }
    if (mip_bias) {
        return Refusal::MipBias;
    }
    if (pending) {
        return Refusal::Pending;
    }
    if (!epoch_ok) {
        return Refusal::Epoch;
    }
    if (!record_allowed) {
        return Refusal::NotAllowed;
    }
    return shadow ? Refusal::Shadow : Refusal::None;
}

void NotePassStart() {
    tls.open = true;
    tls.certified = true;
    tls.active = false;
    tls.had_normal = false;
    tls.light_draws = 0;
    tls.pass_state = {};
    // The vertex memo names the open pass's buffers and layout.
    ResetLightVertexMemo();
}

void NotePassEnd() {
    if (!tls.open) {
        return;
    }
    tls.open = false;
    if (tls.light_draws != 0) {
        counters.passes.fetch_add(1, std::memory_order_relaxed);
        (tls.had_normal ? counters.mixed_passes : counters.whole_passes)
            .fetch_add(1, std::memory_order_relaxed);
    }
    tls.pass_state = {};
    ResetLightVertexMemo();
}

void NoteDraw(bool ready) {
    if (!tls.open) {
        return;
    }
    tls.certified = tls.certified && ready;
    if (!ready) {
        tls.had_normal = true;
    }
}
bool Active() noexcept {
    return tls.active;
}

bool NeedCapture() noexcept {
    // Shadow only counts the decision; nothing would reuse the capture.
    return tls.open && !tls.pass_state.valid && Enabled();
}

bool TargetsNeedOrdinaryBegin(VideoCore::TextureCache& bine_cache) {
    auto& pass = tls.pass_state;
    if (!pass.valid) {
        return true;
    }
    const auto bine_needs = [&bine_cache](VideoCore::ImageId bine_id) {
        if (!bine_id) {
            return false;
        }
        const auto& bine_binding = bine_cache.GetImage(bine_id).BindingState();
        return bine_binding.is_bound != 0 || bine_binding.needs_rebind != 0;
    };
    for (const auto bine_id : pass.cb_ids) {
        if (bine_needs(bine_id)) {
            pass.valid = false;
            return true;
        }
    }
    if (bine_needs(pass.db_id)) {
        pass.valid = false;
        return true;
    }
    return false;
}


const char* RefusalName(Refusal refusal) noexcept {
    const auto index = std::size_t(refusal);
    return index < std::size(RefusalNames) ? RefusalNames[index] : "?";
}

} // namespace Vulkan::PassLight
namespace Vulkan {

bool Rasterizer::PassLightWants(PassLight::Refusal& refusal, const GraphicsPipeline* pipeline,
                                u64 ready_inv_epoch, u64 ready_req_seq) {
    const PassLight::Mode mode = PassLight::GetMode();
    if (mode == PassLight::Mode::Off) {
        refusal = PassLight::Refusal::Off;
        return false;
    }
    const bool ready = pipeline != nullptr && pipeline->UsesReady();
    const bool pool_worker = DrawPipe::InPassWorker();
    const bool motion = ready && pipeline->GetGraphicsKey().motion_vectors != 0;
    const auto& regs = Regs();
    const bool display = regs.color_buffers[0] &&
                         FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address());
    const bool zero_count = regs.num_indices == 0;
    const bool big_mrt = ready && pipeline->UsesReadyImages() &&
                         std::popcount(pipeline->GetGraphicsKey().mrt_mask & 0xffu) >= 5;
    if (big_mrt) {
        // The gate refreshes this before it reads it (review 4.2); so does the light decision.
        UpdateReadyMipBias();
    }
    const bool mip_bias =
        big_mrt &&
        (V2Ready::SceneMipBiasActive()
             ? (!ShaderV2::ReadyMipBiasWanted() || !pipeline->UsesReadySceneMipBias() ||
                pipeline->StageHasReadyResources(u32(Shader::SwStage::Vertex)))
             : (!ShaderV2::ReadyUnifiedMipBiasWanted() && pipeline->UsesReadySceneMipBias()));
    const bool available = V2Ready::Available();
    const bool pending = available && V2Ready::HasPendingWork();
    const bool epoch_ok = available && !V2Ready::NeedsEpochSync();
    const bool record_allowed =
        ready && available &&
        V2Ready::RecordAllowed(*pipeline, ready_inv_epoch, ready_req_seq, nullptr);
    refusal = PassLight::Decide(mode == PassLight::Mode::Off, mode == PassLight::Mode::Shadow,
                                mode == PassLight::Mode::Mixed, pool_worker,
                                PassLight::tls.open, PassLight::tls.certified, ready, motion,
                                display, zero_count, available, mip_bias, pending, epoch_ok,
                                record_allowed);
    PassLight::counters.draws.fetch_add(1, std::memory_order_relaxed);
    PassLight::counters.refusals[std::size_t(refusal)].fetch_add(1, std::memory_order_relaxed);
    PassLight::Report();
    return refusal == PassLight::Refusal::None;
}

void Rasterizer::DrawLight(const GraphicsPipeline* pipeline, const PreparedDraw* prepared,
                           bool is_indexed, u32 index_offset, u64 ready_inv_epoch,
                           u64 ready_req_seq,
                           const Vulkan::V2Ready::IndexBlock* ready_index,
                           const Vulkan::V2Ready::GpuPrepDraw* pre_dispatched) {
    PassLight::Refusal refusal = PassLight::Refusal::Off;
    if (PassLightWants(refusal, pipeline, ready_inv_epoch, ready_req_seq)) {
        PassLight::tls.active = true;
        ++PassLight::tls.light_draws;
        PassLight::counters.light.fetch_add(1, std::memory_order_relaxed);
        if (PassLight::Stats()) {
            PassLight::counters.stat_draws.fetch_add(1, std::memory_order_relaxed);
        }
        const u64 started = __rdtsc();
        DrawRecord(pipeline, prepared, is_indexed, index_offset, ready_inv_epoch, ready_req_seq,
                   ready_index, pre_dispatched);
        PassLight::counters.light_ticks.fetch_add(__rdtsc() - started,
                                                   std::memory_order_relaxed);
        PassLight::counters.light_samples.fetch_add(1, std::memory_order_relaxed);
        PassLight::tls.active = false;
        return;
    }
    PassLight::tls.had_normal = true;
    // The ordinary path resolves its own vertex streams: the memo of the light one no longer
    // describes what is bound.
    ResetLightVertexMemo();
    const u64 started = __rdtsc();
    DrawRecord(pipeline, prepared, is_indexed, index_offset, ready_inv_epoch, ready_req_seq,
               ready_index, pre_dispatched);
    PassLight::counters.normal_ticks.fetch_add(__rdtsc() - started, std::memory_order_relaxed);
    PassLight::counters.normal_samples.fetch_add(1, std::memory_order_relaxed);
}

void Rasterizer::ReplayRecordedDraw(const GraphicsPipeline* pipeline,
                                    const Shader::Info::UdSnapshot* stages, u32 num_stages,
                                    const Vulkan::V2Ready::IndexBlock* index, bool is_indexed,
                                    u32 index_offset, u64 ready_inv_epoch, u64 ready_req_seq,
                                    u64 dyn_epoch, bool light,
                                    std::span<const Gcn::Buffer> vsharps,
                                    const Vulkan::V2Ready::GpuPrepDraw* pre_dispatched) {
    ASSERT(num_stages <= Shader::Info::MaxUdSnapshots);
    for (u32 i = 0; i < num_stages; ++i) {
        Shader::Info::ud_snapshots[i] = stages[i];
    }
    Shader::Info::num_ud_snapshots = num_stages;
    // The per-draw user data is rewritten every draw: the cached snapshot lookup must see it.
    ++Shader::Info::ud_snapshot_epoch;
    // The record carries the draws' user data itself: no ring entries. The V# snapshot was read
    // on the producer (BB_PASS_RECORD_VSHARP); the worker must not touch the game's SRT (issue
    // #44), so it is the packet's V#s for exactly this draw and cleared afterwards.
    W().num_ring_stages = 0;
    W().packet_vsharps = vsharps;
    W().packet_dyn_state_epoch = dyn_epoch;
    if (light) {
        PassLight::NoteDraw(true);
        DrawLight(pipeline, nullptr, is_indexed, index_offset, ready_inv_epoch, ready_req_seq,
                  index, pre_dispatched);
    } else {
        DrawRecord(pipeline, nullptr, is_indexed, index_offset, ready_inv_epoch, ready_req_seq,
                   index, pre_dispatched);
    }
    W().packet_vsharps = {};
}

bool Rasterizer::CapturePassLightState(const RenderState& state, const DrawBindingContext& ctx,
                                       const GraphicsPipeline* bine_pipeline, bool bine_targets_resolved) {
    auto& pass = PassLight::tls.pass_state;
    const auto& regs = Regs();
    const bool disabled_cc =
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable;
    const bool clear_depth = regs.depth_render_control.depth_clear_enable ||
                             regs.depth_render_control.stencil_clear_enable;
    if (regs.color_control.degamma_enable || disabled_cc || clear_depth ||
        ctx.attachment_feedback_loop || FrameCapture::Active() || BbGnmObjects::Enabled() ||
        draw_split_verify) {
        return false;
    }
    // BB_FAST_PASS_TARGETS fills only the target ids (the descriptions are the previous draw's):
    // a capture must not take a description that may belong to another image.
    if (!bine_targets_resolved) {
        return false;
    }
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    pass = {};
    pass.depth_htile = regs.depth_htile_data_base.GetAddress();
    pass.depth_view = regs.depth_view;
    pass.depth_control = regs.depth_control;
    pass.color_samples = bine_key.color_samples;
    pass.num_samples = bine_key.num_samples;
    pass.mrt_mask = bine_key.mrt_mask;
    pass.feedback_loop = ctx.attachment_feedback_loop;
    pass.scene_size = ctx.push_data.scene_size;
    pass.memo_epoch = W().begin_memo_epoch;
    pass.generation = texture_cache.RegistryGeneration();
    pass.db_extent = W().pipe_db_extent;
    pass.cb_extent = W().pipe_cb_extent;
    pass.signature = PassPool::TargetSignatureRecorded(regs);
    pass.state = state;
    for (u32 slot = 0; slot < Gcn::NUM_COLOR_BUFFERS; ++slot) {
        pass.cb_ids[slot] = ctx.cb_descs[slot].first;
        pass.cb_descs[slot] = ctx.cb_descs[slot].second;
    }
    if (ctx.db_desc.first && !PassLight::DescribesDepth(ctx.db_desc.second)) {
        // A pass whose depth binding would be a colour view is never certified: the bind guard
        // counts it, and its reuse must not put it back into every draw's context.
        pass = {};
        return false;
    }
    pass.db_id = ctx.db_desc.first;
    pass.db_desc = ctx.db_desc.second;
    const bool writes_stencil =
        ctx.db_desc.second.info.props.has_stencil && regs.depth_control.stencil_enable;
    pass.db_written = regs.depth_control.depth_write_enable || writes_stencil;
    pass.valid = true;
    return true;
}

bool Rasterizer::ReusePassLightState(DrawBindingContext& ctx, RenderState& state,
                                     const GraphicsPipeline* bine_pipeline) {
    auto& pass = PassLight::tls.pass_state;
    if (!pass.valid || !scheduler.IsRenderingWith(pass.state)) {
        pass.valid = false;
        return false;
    }
    if (texture_cache.RegistryGeneration() != pass.generation ||
        W().begin_memo_epoch != pass.memo_epoch ||
        std::memcmp(W().pipe_cb_extent.data(), pass.cb_extent.data(),
                    sizeof(pass.cb_extent)) != 0 ||
        W().pipe_db_extent.raw != pass.db_extent.raw) {
        pass.valid = false;
        return false;
    }
    const auto& bine_key = bine_pipeline->GetGraphicsKey();
    if (bine_key.mrt_mask != pass.mrt_mask || bine_key.num_samples != pass.num_samples ||
        bine_key.color_samples != pass.color_samples) {
        pass.valid = false;
        return false;
    }
    const auto& regs = Regs();
    if (regs.color_control.degamma_enable ||
        regs.color_control.mode == Gcn::ColorControl::OperationMode::Disable ||
        regs.depth_render_control.depth_clear_enable ||
        regs.depth_render_control.stencil_clear_enable || FrameCapture::Active() ||
        BbGnmObjects::Enabled() || draw_split_verify) {
        pass.valid = false;
        return false;
    }
    if (PassPool::TargetSignatureRecorded(regs) != pass.signature) {
        pass.valid = false;
        return false;
    }
    // The depth bits that decide the attachment (whether it is bound, its layout and the view's
    // storage usage) and the view itself; depth_func and the stencil test do not change it.
    if (regs.depth_control.stencil_enable != pass.depth_control.stencil_enable ||
        regs.depth_control.depth_enable != pass.depth_control.depth_enable ||
        regs.depth_control.depth_write_enable != pass.depth_control.depth_write_enable ||
        std::memcmp(&regs.depth_view, &pass.depth_view, sizeof(pass.depth_view)) != 0 ||
        regs.depth_htile_data_base.GetAddress() != pass.depth_htile) {
        pass.valid = false;
        return false;
    }
    // The same side effects the target lookup leaves for the rest of the draw; the previous
    // draw's ResetBindings cleared them.
    ctx.cb_descs = {};
    // Only the id: a non-empty depth id must always come with its description (FindTargetMemoized
    // and the pass target snapshot skip the copy while the last depth target is unchanged), and a
    // default ImageDesc describes an R8G8B8A8 view.
    ctx.db_desc.first = {};
    ctx.bound_images.clear();
    for (u32 cb = 0; cb < Gcn::NUM_COLOR_BUFFERS; ++cb) {
        const auto id = pass.cb_ids[cb];
        if (!id) {
            continue;
        }
        ctx.cb_descs[cb] = {id, pass.cb_descs[cb]};
        ctx.bound_images.emplace_back(id);
        texture_cache.MarkFound(id);
        auto& cb_img = texture_cache.GetImage(id);
        cb_img.BindingState().is_target = 1u;
        V2Ready::NoteWrittenTarget(id, cb_img.image_uid);
    }
    if (pass.db_id) {
        ctx.db_desc = {pass.db_id, pass.db_desc};
        ctx.bound_images.emplace_back(pass.db_id);
        texture_cache.MarkFound(pass.db_id);
        auto& db_img = texture_cache.GetImage(pass.db_id);
        db_img.BindingState().is_target = 1u;
        if (pass.db_written) {
            V2Ready::NoteWrittenTarget(pass.db_id, db_img.image_uid);
        }
    }
    ctx.needs_barrier = false;
    ctx.attachment_feedback_loop = pass.feedback_loop;
    // BeginRendering's memo path sets the scene size it resolved; this pass keeps it.
    ctx.push_data.scene_size = pass.scene_size;
    gbuffer_draw =
        camera_motion->Enabled() && std::popcount(bine_key.mrt_mask) >= 5 && bool(pass.db_id);
    v2_motion = {};
    universal_camera_draw = false;
    if (pass.db_id && camera_motion->Enabled()) {
        const auto cam_mode = V2Camera::GetMode();
        if (cam_mode == V2Camera::Mode::Verify) {
            universal_camera_draw = gbuffer_draw;
        } else if (cam_mode == V2Camera::Mode::On && !camera_motion->LegacyCameraSeen() &&
                   std::popcount(bine_key.mrt_mask) >= 1 && !camera_motion->HasPassCamera()) {
            const auto* cam_plan = bine_pipeline->V2MotionPlan(u32(Shader::SwStage::Vertex));
            universal_camera_draw = cam_plan != nullptr && cam_plan->Valid();
        }
        if (universal_camera_draw) {
            const auto& vp = regs.viewports[0];
            universal_depth = pass.db_id;
            universal_x_sign = vp.xscale < 0.0f ? -1.0f : 1.0f;
            universal_y_sign = vp.yscale < 0.0f ? -1.0f : 1.0f;
        }
    }
    state = pass.state;
    return true;
}

} // namespace Vulkan
