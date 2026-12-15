// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shim/bine_core_api_populate.h"

#include "platform/game_vk_pm4_profile.h"
#include "vulkan/vk_common.h"

#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <bine/gpu_resources_abi.h>

#ifndef _WIN32
#include <sys/resource.h>
#endif

#include "bbgpu.h"
#include "common/hash.h"
#include "render/stage_info_serdes.h"
#include "common/thread.h"
#include "core/emulator_settings.h"
#include "cp/command_processor.h"
#include "games/game_profile.h"
#include "gcn/regs.h"
#include "layer/bblayer_gpu_memory.h"
#include "memory/chunk_epoch.h"
#include "memory/fault_sites.h"
#include "memory/writer_census.h"
#include "platform/videoout/videoout.h"
#include "render/game_vk_execute.h"
#include "cp/gnm_direct_tag.h"
#include "render/game_vk_hook_direct.h"
#include "render/game_vk_idle_flush.h"
#include "render/game_vk_recorder.h"
#include "render/gpl_pipeline_cache.h"
#include "render/gpl_spirv_cache.h"
#include "render/pipeline_gpl.h"
#include "render/pipeline_store.h"
#include "render/presenter.h"
#include "render/rasterizer.h"
#include "render/scheduler.h"
#include "render/shader_v2.h"
#include "render/skip_census.h"
#include "render/v2_bind_tables.h"
#include "render/v2_float_modes.h"
#include "render/v2_ready.h"
#include "render/v2_ready_ce_ring.h"
#include "render/v2_ready_census.h"
#include "render/v2_ready_cpu.h"
#include "render/v2_ready_gate.h"
#include "render/v2_ready_reads.h"
#include "render/v2_ready_table_traps.h"
#include "render/vk_breadcrumbs.h"
#include "render/vk_draw_pipe.h"
#include "render/vk_draw_prep.h"
#include "render/vk_frame_capture.h"
#include "render/vk_low_latency.h"
#include "render/vk_submit_sync.h"
#include "resources/ready_bindless_index.h"
#include "shim/bbport_contributors.h"
#include "shim/bbport_guest_memory.h"
#include "shim/bbport_overlay.h"
#include "shim/bbport_sections.h"
#include "shim/bbport_settings.h"
#include "shim/bbport_threads.h"
#include "shim/bbport_timeline.h"
#include "shim/bbport_toggles.h"
#include "shim/bbport_wait_trace.h"
#include "vulkan/instance.h"
#include "vulkan/vk_common.h"

namespace Frontend {
class WindowSDL;
}
extern Frontend::WindowSDL* g_window;

namespace Vulkan {
extern std::atomic<u64> g_bb_compile_ns;
extern std::atomic<u32> g_bb_compiles;
} // namespace Vulkan

extern "C" {
#if defined(__GNUC__) && !defined(_WIN32)
#define BBHOST_WEAK __attribute__((weak))
#else
#define BBHOST_WEAK
#endif
BBHOST_WEAK void runtime_memory_note_write(uintptr_t address, uint64_t size);
BBHOST_WEAK void runtime_re_watch(uint64_t address);
BBHOST_WEAK int runtime_extra_direct_map(uint64_t size, uint64_t alignment, void** out);
BBHOST_WEAK void runtime_memory_set_grow(const uint64_t* size_at, uint64_t initial);
BBHOST_WEAK int runtime_memory_deferred(uint64_t* phys, uint64_t* end);
BBHOST_WEAK int runtime_memory_commit(uint64_t phys, uint64_t size);
BBHOST_WEAK int runtime_memory_decommit(uint64_t phys, uint64_t size);
BBHOST_WEAK void runtime_memory_commit_ahead(uint64_t phys, uint64_t size);
BBHOST_WEAK uintptr_t runtime_memory_resolve(const char* name);
BBHOST_WEAK int runtime_file_translate(const char* guest, char* out, size_t size);
BBHOST_WEAK const char* runtime_file_user_dir(void);
BBHOST_WEAK int runtime_savedata_active_slot(char* dir, size_t size);
#undef BBHOST_WEAK
}

namespace BineHost {
namespace {

static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t));
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t));
static_assert(sizeof(std::atomic<int32_t>) == sizeof(int32_t));
static_assert(sizeof(std::atomic<float>) == sizeof(float));
static_assert(sizeof(std::pair<u32, u32>) == sizeof(BineGvdRegDelta));
static_assert(BINE_STAT_ASC_QUEUE_SUBMITS < BINE_STAT_COUNT);

// Owned host presenter (created from BbGnm::RegisterLib via BineRenderHostOps::presenter_create).
std::unique_ptr<Vulkan::Presenter> g_host_presenter;

Vulkan::Rasterizer* AsRast(void* p) noexcept {
    return reinterpret_cast<Vulkan::Rasterizer*>(p);
}

// ---- BineCoherenceOps ----
int32_t CohChunkTrapped(uint64_t addr, uint64_t size) {
    return BbMem::ChunkEpoch::Trapped(static_cast<VAddr>(addr), size) ? 1 : 0;
}
void CohChunkBump(uint64_t addr, uint64_t size) {
    BbMem::ChunkEpoch::Bump(static_cast<VAddr>(addr), size);
}
void CohChunkInit() {
    BbMem::ChunkEpoch::Init();
}
int32_t CohWriterCensusEnabled() {
    return BbMem::WriterCensus::Enabled() ? 1 : 0;
}
void CohWriterCensusNoteObject(uint64_t addr, uint64_t size) {
    BbMem::WriterCensus::NoteObject(addr, size);
}
void CohWriterCensusReport() {
    BbMem::WriterCensus::Report();
}
void CohFaultSitesReport() {
    BbMem::FaultSites::Report();
}
void CohLayerLookupInPlace(uint64_t va, uint64_t size, BineLayerSourceSpan* out_span) {
    if (!out_span) return;
    *out_span = {};
    const auto res = BbLayer::GpuMemory::Get().Resolve(va, size);
    out_span->kind = static_cast<uint32_t>(res.kind);
    out_span->valid_version = BbLayer::GpuMemory::Get().ValidVersion();
    if (res.kind == BbLayer::Resolution::Kind::InPlace && res.span.source != nullptr &&
        res.span.source->buffer != VK_NULL_HANDLE) {
        out_span->resolved = 1u;
        out_span->source = res.span.source;
        out_span->offset = res.span.offset;
        out_span->base = res.span.source->base;
        out_span->size = res.span.source->size;
    }
}
uint64_t CohLayerValidVersion() {
    return BbLayer::GpuMemory::Get().ValidVersion();
}

// ---- BineTelemetryOps ----
int32_t TelSectionsEnabled() {
    return BbSections::Enabled() ? 1 : 0;
}
void TelSectionsSetCommandThread(int32_t on) {
    BbSections::command_thread = (on != 0);
}
void TelSectionsFrameEnd(uint64_t tsc_hz) {
    BbSections::FrameEnd(tsc_hz);
}
volatile int32_t g_timeline_active_flag{0};
void TelTimelineNote(uint32_t event, uint64_t arg, uint64_t arg2) {
    BbTimeline::Note(static_cast<BbTimeline::Event>(event), arg, arg2);
}
uint32_t TelThreadsAvailable() {
    return BbThreads::Available();
}
void TelThreadsMakeCritical() {
    BbThreads::MakeCritical();
}

std::atomic<uint64_t>* MapStatU64(uint32_t id, uint32_t idx) noexcept {
    switch (id) {
    case BINE_STAT_DRAWS: return &BbStats::draws;
    case BINE_STAT_DISPATCHES: return &BbStats::dispatches;
    case BINE_STAT_SUBMISSIONS: return &BbStats::submissions;
    case BINE_STAT_SPAN_DRAWS: return &BbStats::span_draws;
    case BINE_STAT_V2_DRAWS: return &BbStats::v2_draws;
    case BINE_STAT_EOP_DECODED: return &BbStats::eop_decoded;
    case BINE_STAT_EOP_WRITTEN: return &BbStats::eop_written;
    case BINE_STAT_GPU_LABELS: return &BbStats::gpu_labels;
    case BINE_STAT_SUBMITS_ALLOWED_QUERIES: return &BbStats::submits_allowed_queries;
    case BINE_STAT_SUBMITS_REFUSED: return &BbStats::submits_refused;
    case BINE_STAT_SUBMIT_DONE_CALLS: return &BbStats::submit_done_calls;
    case BINE_STAT_GNM_FRAME_WAITS: return &BbStats::gnm_frame_waits;
    case BINE_STAT_GNM_FRAME_WAIT_NS: return &BbStats::gnm_frame_wait_ns;
    case BINE_STAT_ASC_SUBMITS: return &BbStats::asc_submits;
    case BINE_STAT_ASC_DISPATCHES: return &BbStats::asc_dispatches;
    case BINE_STAT_ASC_WAITS: return &BbStats::asc_waits;
    case BINE_STAT_ASC_WAIT_BLOCKS: return &BbStats::asc_wait_blocks;
    case BINE_STAT_ASC_SEM_SIGNALS: return &BbStats::asc_sem_signals;
    case BINE_STAT_ASC_SEM_WAITS: return &BbStats::asc_sem_waits;
    case BINE_STAT_ASC_RELEASES: return &BbStats::asc_releases;
    case BINE_STAT_ASC_ACQUIRES: return &BbStats::asc_acquires;
    case BINE_STAT_ASC_QUEUE_SUBMITS:
        return idx < BbStats::AscCensusQueues ? &BbStats::asc_queue_submits[idx] : nullptr;
    case BINE_STAT_ASC_QUEUE_DISPATCHES:
        return idx < BbStats::AscCensusQueues ? &BbStats::asc_queue_dispatches[idx] : nullptr;
    case BINE_STAT_ASC_QUEUE_WAITS:
        return idx < BbStats::AscCensusQueues ? &BbStats::asc_queue_waits[idx] : nullptr;
    case BINE_STAT_ASC_QUEUE_WAIT_BLOCKS:
        return idx < BbStats::AscCensusQueues ? &BbStats::asc_queue_wait_blocks[idx] : nullptr;
    case BINE_STAT_ASC_QUEUE_SEM_SIGNALS:
        return idx < BbStats::AscCensusQueues ? &BbStats::asc_queue_sem_signals[idx] : nullptr;
    case BINE_STAT_ASC_QUEUE_SEM_WAITS:
        return idx < BbStats::AscCensusQueues ? &BbStats::asc_queue_sem_waits[idx] : nullptr;
    case BINE_STAT_ASC_QUEUE_RELEASES:
        return idx < BbStats::AscCensusQueues ? &BbStats::asc_queue_releases[idx] : nullptr;
    case BINE_STAT_GUEST_SUBMIT_STAMP: return &BbStats::guest_submit_stamp;
    case BINE_STAT_STARTED_SUBMIT_STAMP: return &BbStats::started_submit_stamp;
    case BINE_STAT_RANGE_ALLOCATORS:
        return idx < BbStats::range_allocators.size() ? &BbStats::range_allocators[idx] : nullptr;
    case BINE_STAT_RANGE_LIVE:
        return idx < BbStats::range_live.size() ? &BbStats::range_live[idx] : nullptr;
    case BINE_STAT_RANGE_BYTES:
        return idx < BbStats::range_bytes.size() ? &BbStats::range_bytes[idx] : nullptr;
    case BINE_STAT_GPU_FRAMES: return &BbStats::gpu_frames;
    case BINE_STAT_GPU_USER_US: return &BbStats::gpu_user_us;
    case BINE_STAT_GPU_SYS_US: return &BbStats::gpu_sys_us;
    case BINE_STAT_GPU_VOL_SWITCHES: return &BbStats::gpu_vol_switches;
    case BINE_STAT_GPU_INVOL_SWITCHES: return &BbStats::gpu_invol_switches;
    case BINE_STAT_GPU_RANGE_ALLOCS: return &BbStats::gpu_range_allocs;
    case BINE_STAT_GPU_RANGE_ALLOC_BYTES: return &BbStats::gpu_range_alloc_bytes;
    case BINE_STAT_FRAME_NUMBER: return reinterpret_cast<std::atomic<uint64_t>*>(&BbStats::frame_number);
    case BINE_STAT_GPU_MINOR_FAULTS: return &BbStats::gpu_minor_faults;
    case BINE_STAT_GPU_IDLE_NS: return &BbStats::gpu_idle_ns;
    default: return nullptr;
    }
}

void TelStatsAdd(uint32_t id, uint32_t idx, uint64_t delta) {
    if (auto* p = MapStatU64(id, idx)) p->fetch_add(delta, std::memory_order_relaxed);
}
void TelStatsStoreU64(uint32_t id, uint32_t idx, uint64_t val) {
    if (id == BINE_STAT_GPU_MINOR_FAULTS) {
        BbStats::gpu_minor_faults.store(val, std::memory_order_relaxed);
        return;
    }
    if (auto* p = MapStatU64(id, idx)) p->store(val, std::memory_order_release);
}
uint64_t TelStatsLoadU64(uint32_t id, uint32_t idx) {
    if (id == BINE_STAT_ENABLED) return BbStats::enabled ? 1ull : 0ull;
    if (id == BINE_STAT_FRAME_NUMBER) return static_cast<uint64_t>(BbStats::frame_number.load(std::memory_order_relaxed));
    if (auto* p = MapStatU64(id, idx)) return p->load(std::memory_order_relaxed);
    return 0ull;
}
void TelStatsStoreI32(uint32_t id, int32_t val) {
    if (id == BINE_STAT_GPU_THREAD_CLOCK) BbStats::gpu_thread_clock.store(val, std::memory_order_relaxed);
}

void TelReadFrameStats(BineFrameStatsSnapshot* out, int32_t ex) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    const auto rd = [ex](std::atomic<uint64_t>& a) {
        return ex ? a.exchange(0, std::memory_order_relaxed) : a.load(std::memory_order_relaxed);
    };
    const auto ldn = [](const std::atomic<uint64_t>& a) { return a.load(std::memory_order_relaxed); };
    out->protect_calls = ldn(BbStats::protect_calls);
    out->protect_pages = ldn(BbStats::protect_pages);
    out->protect_revoke_calls = ldn(BbStats::protect_revoke_calls);
    out->protect_revoke_pages = ldn(BbStats::protect_revoke_pages);
    out->gpu_minor_faults = ldn(BbStats::gpu_minor_faults);
    out->gpu_signal_faults = ldn(BbStats::gpu_signal_faults);
    out->t_copy_cpu = ldn(BbStats::t_copy_cpu);
    out->copy_sys_us = ldn(BbStats::copy_sys_us);
    out->copy_minflt = ldn(BbStats::copy_minflt);
    out->read_faults = ldn(BbStats::read_faults);
    out->t_read_faults = ldn(BbStats::t_read_faults);
    out->t_write_faults = ldn(BbStats::t_write_faults);
    out->t_copy = ldn(BbStats::t_copy);
    out->copy_bytes = ldn(BbStats::copy_bytes);
    out->t_resident = ldn(BbStats::t_resident);
    out->t_protect = ldn(BbStats::t_protect);
    out->t_image_create = ldn(BbStats::t_image_create);
    out->t_refresh = ldn(BbStats::t_refresh);
    out->t_staging = ldn(BbStats::t_staging);
    out->t_host_wait = ldn(BbStats::t_host_wait);
    out->draws = ldn(BbStats::draws);
    out->dispatches = ldn(BbStats::dispatches);
    out->submissions = ldn(BbStats::submissions);
    out->span_draws = ldn(BbStats::span_draws);
    out->v2_draws = ldn(BbStats::v2_draws);
    out->gpu_sys_us = ldn(BbStats::gpu_sys_us);
    out->gpu_user_us = ldn(BbStats::gpu_user_us);
    out->gpu_invol_switches = ldn(BbStats::gpu_invol_switches);
    out->gpu_vol_switches = ldn(BbStats::gpu_vol_switches);
    out->images_registered = ldn(BbStats::images_registered);
    out->image_upload_bytes = ldn(BbStats::image_upload_bytes);
    out->buffer_upload_bytes = ldn(BbStats::buffer_upload_bytes);
    out->t_vk_submit = ldn(BbStats::t_vk_submit);
    out->n_vk_submit = ldn(BbStats::n_vk_submit);
    out->t_img_create = ldn(BbStats::t_img_create);
    out->t_img_alloc = ldn(BbStats::t_img_alloc);
    out->t_img_bind = ldn(BbStats::t_img_bind);
    out->t_vk_alloc = ldn(BbStats::t_vk_alloc);
    out->t_vk_free = ldn(BbStats::t_vk_free);
    out->n_vk_alloc = ldn(BbStats::n_vk_alloc);
    out->n_vk_free = ldn(BbStats::n_vk_free);
    out->device_alloc_bytes = ldn(BbStats::device_alloc_bytes);
    out->device_free_bytes = ldn(BbStats::device_free_bytes);
    out->vk_image_bytes = ldn(BbStats::vk_image_bytes);
    out->live_image_bytes = ldn(BbStats::live_image_bytes);
    out->live_images = ldn(BbStats::live_images);
    out->residency_alloc_bytes = ldn(BbStats::residency_alloc_bytes);
    out->residency_unused_bytes = ldn(BbStats::residency_unused_bytes);
    out->residency_chunk_count = ldn(BbStats::residency_chunk_count);
    out->gc_used_bytes = ldn(BbStats::gc_used_bytes);
    out->gc_trigger_bytes = ldn(BbStats::gc_trigger_bytes);
    out->layer_mprotects = ldn(BbStats::layer_mprotects);
    out->layer_entries_written = ldn(BbStats::layer_entries_written);
    for (size_t i = 0; i < 12; ++i) out->t_layer[i] = ldn(BbStats::t_layer[i]);
    out->present_wait_ns = ldn(BbStats::present_wait_ns);
    out->hot_pages = BbStats::hot_pages.load(std::memory_order_relaxed);
    out->v2_bindless_draws = ldn(BbStats::v2_bindless_draws);
    out->v2_bindless_stable_draws = ldn(BbStats::v2_bindless_stable_draws);
    for (size_t i = 0; i < 16; ++i) out->v2_bindless_refusals[i] = ldn(BbStats::v2_bindless_refusals[i]);
    for (size_t i = 0; i < 6; ++i) out->v2_bindless_image_misses[i] = ldn(BbStats::v2_bindless_image_misses[i]);
    out->gpl_fast_links = ldn(BbStats::gpl_fast_links);
    out->gpl_fast_link_total_ns = ldn(BbStats::gpl_fast_link_total_ns);
    out->gpl_optimized_links = ldn(BbStats::gpl_optimized_links);
    out->gpl_optimized_hits = ldn(BbStats::gpl_optimized_hits);
    out->gpl_optimized_link_total_ns = ldn(BbStats::gpl_optimized_link_total_ns);
    out->gpl_pre_raster_hits = ldn(BbStats::gpl_pre_raster_hits);
    out->gpl_pre_raster_misses = ldn(BbStats::gpl_pre_raster_misses);
    out->gpl_fs_hits = ldn(BbStats::gpl_fs_hits);
    out->gpl_fs_misses = ldn(BbStats::gpl_fs_misses);
    out->gpl_lib_hits = ldn(BbStats::gpl_lib_hits);
    out->gpl_lib_misses = ldn(BbStats::gpl_lib_misses);
    out->v2_ready_draws = ldn(BbStats::v2_ready_draws);
    out->v2_ready_index_pushed = ldn(BbStats::v2_ready_index_pushed);
    out->v2_ready_index_fallback = ldn(BbStats::v2_ready_index_fallback);
    out->v2_ready_index_mismatch = ldn(BbStats::v2_ready_index_mismatch);
    out->v2_table_draws = ldn(BbStats::v2_table_draws);
    out->v2_table_full_draws = ldn(BbStats::v2_table_full_draws);
    for (size_t i = 0; i < 4; ++i) {
        out->range_allocators[i] = ldn(BbStats::range_allocators[i]);
        out->range_live[i] = ldn(BbStats::range_live[i]);
        out->range_bytes[i] = ldn(BbStats::range_bytes[i]);
    }
    out->eop_decoded = ldn(BbStats::eop_decoded);
    out->eop_written = ldn(BbStats::eop_written);
    out->section_a_decode_cycles = ldn(BbSections::cycles[BbSections::ADecode]);
    out->section_b_packet_cycles = ldn(BbSections::cycles[BbSections::Packet]);
    out->gpu_thread_clock = BbStats::gpu_thread_clock.load(std::memory_order_relaxed);

    // Exchanged (window-resetting) counters when ex != 0:
    out->bb_compiles = ex ? Vulkan::g_bb_compiles.exchange(0) : Vulkan::g_bb_compiles.load();
    out->bb_compile_ns = rd(Vulkan::g_bb_compile_ns);
    out->direct_recordings = rd(Vulkan::Scheduler::direct_recordings);
    out->recorded_submissions = rd(Vulkan::Scheduler::recorded_submissions);
    out->recorded_segments = rd(Vulkan::Scheduler::recorded_segments);
    out->tracker_faults = rd(BbStats::tracker_faults);
    out->tick_wait_ns = rd(BbStats::tick_wait_ns);
    out->present_call_ns = rd(BbStats::present_call_ns);
    out->v2_bindless_relayouts = rd(BbStats::v2_bindless_relayouts);
    out->v2_bindless_pool_full = rd(BbStats::v2_bindless_pool_full);
    out->v2_bindless_stale_retire_img = rd(BbStats::v2_bindless_stale_retire_img);
    out->v2_bindless_stale_retire_smp = rd(BbStats::v2_bindless_stale_retire_smp);
    out->v2_bindless_stale_retire_live = rd(BbStats::v2_bindless_stale_retire_live);
    out->gpu_idle_ns = rd(BbStats::gpu_idle_ns);
    out->sync_recording_ns = rd(BbStats::sync_recording_ns);
    out->host_copies_wait_ns = rd(BbStats::host_copies_wait_ns);
    out->host_copy_waits = rd(BbStats::host_copy_waits);
    out->host_copy_waits_skipped = rd(BbStats::host_copy_waits_skipped);
    out->copy_threads_wait_ns = rd(BbStats::copy_threads_wait_ns);
    out->frame_pool_wait_ns = rd(BbStats::frame_pool_wait_ns);
    out->reduced_draws = rd(BbStats::reduced_draws);
    out->scene_draws = rd(BbStats::scene_draws);
    out->vram_idle_bytes = rd(BbStats::vram_idle_bytes);
    out->vram_unmapped_bytes = rd(BbStats::vram_unmapped_bytes);
    out->vram_chunks_freed_bytes = rd(BbStats::vram_chunks_freed_bytes);
    out->evacuations = rd(BbStats::evacuations);
    out->evac_kept_gpu = rd(BbStats::evac_kept_gpu);
    out->evac_kept_other = rd(BbStats::evac_kept_other);
    out->gc_freed_images = rd(BbStats::gc_freed_images);
    out->gc_kept_images = rd(BbStats::gc_kept_images);
    out->multi_draw_batches = rd(BbStats::multi_draw_batches);
    out->multi_draw_merged = rd(BbStats::multi_draw_merged);
    out->dedup_pipe = rd(BbStats::dedup_pipe);
    out->dedup_push = rd(BbStats::dedup_push);
    out->dedup_set0 = rd(BbStats::dedup_set0);
    out->dedup_vi = rd(BbStats::dedup_vi);
    out->dedup_vb = rd(BbStats::dedup_vb);
    out->dedup_ib = rd(BbStats::dedup_ib);
    out->cpu_write_notes = rd(BbStats::cpu_write_notes);
    out->cpu_write_note_bytes = rd(BbStats::cpu_write_note_bytes);
    out->fast_writer_faults = rd(BbStats::fast_writer_faults);
    out->geometry_draws = rd(BbStats::geometry_draws);
    out->vertex_bytes[0] = rd(BbStats::vertex_bytes[0]);
    out->vertex_bytes[1] = rd(BbStats::vertex_bytes[1]);
    out->index_bytes[0] = rd(BbStats::index_bytes[0]);
    out->index_bytes[1] = rd(BbStats::index_bytes[1]);
    out->bound_in_place_bytes = rd(BbStats::bound_in_place_bytes);
    out->bound_in_place_written_bytes = rd(BbStats::bound_in_place_written_bytes);
    out->bound_vram_bytes = rd(BbStats::bound_vram_bytes);
    out->gpu_data_updates = rd(BbStats::gpu_data_updates);
    out->copied_back_blocks = rd(BbStats::copied_back_blocks);
    out->readbacks = rd(BbStats::readbacks);
    out->late_vram_writes = rd(BbStats::late_vram_writes);
    for (size_t i = 0; i < 64; ++i) {
        out->asc_queue_submits[i] = rd(BbStats::asc_queue_submits[i]);
        out->asc_queue_dispatches[i] = rd(BbStats::asc_queue_dispatches[i]);
        out->asc_queue_waits[i] = rd(BbStats::asc_queue_waits[i]);
        out->asc_queue_wait_blocks[i] = rd(BbStats::asc_queue_wait_blocks[i]);
        out->asc_queue_sem_signals[i] = rd(BbStats::asc_queue_sem_signals[i]);
        out->asc_queue_sem_waits[i] = rd(BbStats::asc_queue_sem_waits[i]);
        out->asc_queue_releases[i] = rd(BbStats::asc_queue_releases[i]);
    }
    out->asc_dispatches = rd(BbStats::asc_dispatches);
    out->asc_waits = rd(BbStats::asc_waits);
    out->asc_wait_blocks = rd(BbStats::asc_wait_blocks);
    out->asc_sem_signals = rd(BbStats::asc_sem_signals);
    out->asc_sem_waits = rd(BbStats::asc_sem_waits);
    out->asc_releases = rd(BbStats::asc_releases);
    out->asc_acquires = rd(BbStats::asc_acquires);
    out->submit_done_calls = rd(BbStats::submit_done_calls);
    out->submits_allowed_queries = rd(BbStats::submits_allowed_queries);
    out->submits_refused = rd(BbStats::submits_refused);
    out->gnm_frame_waits = rd(BbStats::gnm_frame_waits);
    out->gnm_frame_wait_ns = rd(BbStats::gnm_frame_wait_ns);
    out->asc_submits = rd(BbStats::asc_submits);
    out->gpu_labels = rd(BbStats::gpu_labels);
    out->idle_flushes = rd(BbStats::idle_flushes);
    out->drain_flushes = rd(BbStats::drain_flushes);
    out->stream_submits = rd(BbStats::stream_submits);
    out->game_vk_idle_flushes = rd(BbStats::game_vk_idle_flushes);
    out->game_vk_idle_caps = rd(BbStats::game_vk_idle_caps);
    out->game_vk_idle_checks = rd(BbStats::game_vk_idle_checks);
    out->game_vk_idle_busy = rd(BbStats::game_vk_idle_busy);
    out->shadow_copies = rd(BbStats::shadow_copies);
    out->shadow_bytes = rd(BbStats::shadow_bytes);
    out->write_shadow_copies = rd(BbStats::write_shadow_copies);
    out->write_shadow_bytes = rd(BbStats::write_shadow_bytes);
    out->write_shadow_hits = rd(BbStats::write_shadow_hits);
    out->write_shadow_misses = rd(BbStats::write_shadow_misses);
    out->gpu_range_allocs = rd(BbStats::gpu_range_allocs);
    out->gpu_range_alloc_bytes = rd(BbStats::gpu_range_alloc_bytes);

    Vulkan::VmaDeviceUsage(out->vma_blocks, out->vma_used);
    Vulkan::VmaDeviceBudget(out->vma_budget_used, out->vma_budget_total);
    out->ready_wanted = Vulkan::ShaderV2::ReadyWanted() ? 1u : 0u;
    out->ready_images_wanted = Vulkan::ShaderV2::ReadyImagesWanted() ? 1u : 0u;
    out->ready_details_wanted =
        (Vulkan::ShaderV2::ReadyLog() || Vulkan::ShaderV2::ReadyVerifyWanted() ||
         Vulkan::ShaderV2::ReadyGpuFlatPrepVerify() || Vulkan::V2ReadyCensus::Enabled())
            ? 1u
            : 0u;
}

void TelPrintWindowReports(double window_s, uint32_t frames, int32_t include_ready_summary) {
    if (Vulkan::ShaderV2::ReadyWanted()) {
        Vulkan::V2Ready::PrintCpuSummary();
        Vulkan::V2Ready::PrintPrepareCounters();
        Vulkan::V2Ready::PrintPassTrace();
        Vulkan::V2ReadyReads::PrintSummary();
        if (include_ready_summary) {
            Vulkan::V2Ready::PrintSummary();
        }
    }
    SkipCensus::Report(frames);
    BbMem::FaultSites::Report();
    Vulkan::Breadcrumbs::PrintProgress();
    BbWaitTrace::Report(window_s);
}

// ---- BineSettingsOps ----
int32_t SetGetI32(uint32_t key) {
    auto& s = BbSettings::Get();
    switch (key) {
    case BINE_SET_MENU_LANGUAGE: return static_cast<int32_t>(s.menu_language.load());
    case BINE_SET_MENU_LANGUAGE_CHOSEN: return s.menu_language_chosen.load() ? 1 : 0;
    case BINE_SET_UPSCALER: return s.upscaler.load();
    case BINE_SET_PRESET: return s.preset.load();
    case BINE_SET_SHARPEN: return s.sharpen.load() ? 1 : 0;
    case BINE_SET_JITTER: return s.jitter.load() ? 1 : 0;
    case BINE_SET_REACTIVE: return s.reactive.load() ? 1 : 0;
    case BINE_SET_OBJECT_MOTION: return s.object_motion.load() ? 1 : 0;
    case BINE_SET_DEBUG_VIEW: return s.debug_view.load();
    case BINE_SET_SHOW_FPS: return s.show_fps.load() ? 1 : 0;
    case BINE_SET_VBAO: return s.vbao.load() ? 1 : 0;
    case BINE_SET_LIGHT_GRID_OPT: return s.light_grid_opt.load() ? 1 : 0;
    case BINE_SET_MODEL_LOD: return s.model_lod.load();
    case BINE_SET_ANTI_ALIASING: return s.anti_aliasing.load();
    case BINE_SET_TEXTURE_QUALITY: return s.texture_quality.load();
    case BINE_SET_FSR4_MODEL: return s.fsr4_model.load();
    case BINE_SET_FXAA_FORCED: return s.fxaa_forced.load() ? 1 : 0;
    case BINE_SET_ASPECT: return s.aspect.load();
    case BINE_SET_OUTPUT_RES: return static_cast<int32_t>(s.output_res.load());
    case BINE_SET_OUTPUT_AUTO: return s.output_auto.load() ? 1 : 0;
    case BINE_SET_LIVE_RESOLUTION: return s.live_resolution.load();
    case BINE_SET_FRAME_GENERATION: return s.frame_generation.load();
    case BINE_SET_FRAME_GEN_MULTIPLIER: return s.frame_generation_multiplier.load();
    case BINE_SET_FRAME_GEN_SUPPORTED: return s.frame_generation_supported.load() ? 1 : 0;
    case BINE_SET_FRAME_GEN_RESTART: return s.frame_generation_restart.load() ? 1 : 0;
    case BINE_SET_SCENE_PROXIES: return s.scene_proxies.load() ? 1 : 0;
    case BINE_SET_DLSSG_MAX_MULT: return s.dlssg_max_multiplier.load();
    case BINE_SET_LOW_LATENCY: return s.low_latency.load();
    case BINE_SET_LOW_LATENCY_SUPPORTED: return s.low_latency_supported.load() ? 1 : 0;
    case BINE_SET_LOW_LATENCY_BACKEND: return s.low_latency_backend.load();
    case BINE_SET_FRAME_GEN_NOW: return s.frame_gen_now.load();
    case BINE_SET_FSR4_SUPPORTED: return s.fsr4_supported.load() ? 1 : 0;
    case BINE_SET_UPSCALER_EXTENDED_CAP: return s.fsr411_supported.load() ? 1 : 0;
    case BINE_SET_FSR_AMD_SUPPORTED: return s.fsr_amd_supported.load() ? 1 : 0;
    case BINE_SET_FG_AMD_SUPPORTED: return s.fg_amd_supported.load() ? 1 : 0;
    case BINE_SET_DLSS_SUPPORTED: return s.dlss_supported.load() ? 1 : 0;
    case BINE_SET_FSR4_MODELS_AVAILABLE: return static_cast<int32_t>(s.fsr4_models_available.load());
    case BINE_SET_FSR_AMD_MODELS: return static_cast<int32_t>(s.fsr_amd_models.load());
    default: return 0;
    }
}
void SetSetI32(uint32_t key, int32_t val) {
    auto& s = BbSettings::Get();
    switch (key) {
    case BINE_SET_UPSCALER: s.upscaler.store(val); break;
    case BINE_SET_PRESET: s.preset.store(val); break;
    case BINE_SET_SHARPEN: s.sharpen.store(val != 0); break;
    case BINE_SET_JITTER: s.jitter.store(val != 0); break;
    case BINE_SET_REACTIVE: s.reactive.store(val != 0); break;
    case BINE_SET_OBJECT_MOTION: s.object_motion.store(val != 0); break;
    case BINE_SET_LIGHT_GRID_OPT: s.light_grid_opt.store(val != 0); break;
    case BINE_SET_MODEL_LOD: s.model_lod.store(val); break;
    case BINE_SET_ANTI_ALIASING: s.anti_aliasing.store(val); break;
    case BINE_SET_TEXTURE_QUALITY: s.texture_quality.store(val); break;
    case BINE_SET_ASPECT: s.aspect.store(val); break;
    case BINE_SET_OUTPUT_RES: s.output_res.store(static_cast<uint32_t>(val)); break;
    case BINE_SET_OUTPUT_AUTO: s.output_auto.store(val != 0); break;
    case BINE_SET_LIVE_RESOLUTION: s.live_resolution.store(val); break;
    case BINE_SET_FRAME_GENERATION: s.frame_generation.store(val); break;
    case BINE_SET_LOW_LATENCY: s.low_latency.store(val); break;
    default: break;
    }
}
float SetGetF32(uint32_t key) {
    auto& s = BbSettings::Get();
    switch (key) {
    case BINE_SET_SHARPNESS: return s.sharpness.load();
    case BINE_SET_REACTIVE_SCALE: return s.reactive_scale.load();
    case BINE_SET_REACTIVE_THRESHOLD: return s.reactive_threshold.load();
    case BINE_SET_REACTIVE_MAX: return s.reactive_max.load();
    case BINE_SET_GAME_FPS: return s.game_fps.load();
    default: return 0.0f;
    }
}
void SetSetF32(uint32_t key, float val) {
    auto& s = BbSettings::Get();
    switch (key) {
    case BINE_SET_SHARPNESS: s.sharpness.store(val); break;
    default: break;
    }
}
int32_t SetGetEffect(int32_t idx) {
    if (idx < 0 || idx >= BbSettings::EffectCount) return 0;
    return BbSettings::Get().effects[idx].load() ? 1 : 0;
}
void SetSetEffect(int32_t idx, int32_t val) {
    if (idx < 0 || idx >= BbSettings::EffectCount) return;
    BbSettings::Get().effects[idx].store(val != 0);
}
int32_t SetEffectCount() { return BbSettings::EffectCount; }
int32_t SetEffectInfo(int32_t idx, const char** out_key, const char** out_label,
                      const char** out_label_ru, int32_t* out_default_on, int32_t* out_hot) {
    if (idx < 0 || idx >= BbSettings::EffectCount) return 0;
    const auto& ef = BbSettings::Effects[idx];
    if (out_key) *out_key = ef.key;
    if (out_label) *out_label = ef.label;
    if (out_label_ru) *out_label_ru = ef.label_ru;
    if (out_default_on) *out_default_on = ef.default_on ? 1 : 0;
    if (out_hot) *out_hot = BbSettings::IsHotEffect(idx) ? 1 : 0;
    return 1;
}
const char* SetGetStr(uint32_t key) {
    auto& s = BbSettings::Get();
    switch (key) {
    case BINE_SET_FSR4_PROBLEM: return s.fsr4_problem.load();
    case BINE_SET_FSR_AMD_PROVIDER: return s.fsr_amd_provider.load();
    case BINE_SET_FG_AMD_PROVIDER: return s.fg_amd_provider.load();
    case BINE_SET_FG_AMD_PROBLEM: return s.fg_amd_problem.load();
    case BINE_SET_DLSS_PROBLEM: return s.dlss_problem.load();
    case BINE_SET_FRAME_GEN_PROBLEM: return s.frame_generation_problem.load();
    case BINE_SET_FSR4_MODEL_ACTIVE: return s.fsr4_model_active.load();
    default: return nullptr;
    }
}
void SetSave() { BbSettings::Save(); }
void SetSyncAa() { BbSettings::SyncAntiAliasing(); }
const char* SetMenuText(const char* en, const char* ru) { return BbSettings::MenuText(en, ru); }
const char* SetAspectKey(int32_t aspect) { return BbSettings::AspectKey(aspect); }
int32_t SetResolvedAspect(int32_t aspect) { return BbSettings::ResolvedAspect(aspect); }
int32_t SetGetOutputs(int32_t aspect, BineOutputSize* out_sizes, int32_t max_count) {
    const auto list = BbSettings::Outputs(aspect);
    const int32_t n = std::min<int32_t>(list.count, max_count);
    for (int32_t i = 0; i < n; ++i) {
        out_sizes[i] = {list.sizes[i].width, list.sizes[i].height};
    }
    return list.count;
}
BineOutputSize SetNearestOutput(int32_t aspect, BineOutputSize size) {
    const auto o = BbSettings::NearestOutput(aspect, {size.width, size.height});
    return {o.width, o.height};
}
BineOutputSize SetCurrentOutput() {
    const auto o = BbSettings::CurrentOutput();
    return {o.width, o.height};
}
int32_t SetSizeText(BineOutputSize size, char* out, uint32_t cap) {
    if (!out || cap == 0) return 0;
    const std::string t = BbSettings::SizeText({size.width, size.height});
    const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(t.size()), cap - 1);
    std::memcpy(out, t.data(), n);
    out[n] = '\0';
    return static_cast<int32_t>(n);
}
const char* SetPresetName(int32_t p) { return BbSettings::PresetName(p); }
const char* SetUpscalerName(int32_t u) { return BbSettings::UpscalerName(u); }
const char* SetFrameGenName(int32_t fg) { return BbSettings::FrameGenName(fg); }
const char* SetLowLatencyName(int32_t ll) { return BbSettings::LowLatencyName(ll); }
int32_t SetEffectiveLowLatency() { return BbSettings::EffectiveLowLatency(); }
int32_t SetRenderPreset() { return BbSettings::RenderPreset(); }
int32_t SetResolutionNeedsRestart() { return BbSettings::ResolutionNeedsRestart() ? 1 : 0; }
int32_t SetFixedRenderSession() { return BbSettings::FixedRenderSession() ? 1 : 0; }
int32_t SetHybridSession() { return BbSettings::HybridSession() ? 1 : 0; }
int32_t SetOverlayCapturesInput() { return BbOverlay::CapturesInput() ? 1 : 0; }
int32_t SetOverlayMenuOpen() { return BbOverlay::MenuOpen() ? 1 : 0; }
void SetOverlayBanner(const char* text) { BbOverlay::SetBanner(text); }

// ---- BineReadyOps ----
int32_t RdyWanted() { return Vulkan::ShaderV2::ReadyWanted() ? 1 : 0; }
int32_t RdyImagesWanted() { return Vulkan::ShaderV2::ReadyImagesWanted() ? 1 : 0; }
int32_t RdyGeomTessWanted() { return Vulkan::ShaderV2::ReadyGeomTessWanted() ? 1 : 0; }
int32_t RdyIndexOnWorkersWanted() { return Vulkan::V2Ready::IndexOnWorkersWanted() ? 1 : 0; }
int32_t RdyNonReadyAdmitWanted() { return Vulkan::V2Ready::NonReadyAdmitWanted() ? 1 : 0; }
int32_t RdyContextUnavailable() { return Vulkan::V2Ready::ContextUnavailable() ? 1 : 0; }
int32_t RdyHasTableFlushWork() { return Vulkan::V2Ready::HasTableFlushWork() ? 1 : 0; }
int32_t RdySceneMipBiasActive() { return Vulkan::V2Ready::SceneMipBiasActive() ? 1 : 0; }
int32_t RdyHasPipelineLayout() { return Vulkan::V2Ready::PipelineLayout() ? 1 : 0; }
uint32_t RdyCurrentEpoch() { return Vulkan::V2Ready::CurrentEpoch(); }
uint32_t RdyPublishedEpoch() { return Vulkan::V2Ready::PublishedEpoch(); }
uint64_t RdyInvalidationEpoch() { return Vulkan::V2Ready::InvalidationEpoch(); }
uint64_t RdyRegistrationSeq() { return Vulkan::V2Ready::RegistrationSeq(); }
uint64_t RdyPublishedSeq() { return Vulkan::V2Ready::PublishedSeq(); }
uint64_t RdyIndexGeneration() { return Vulkan::V2Ready::IndexGeneration(); }
int32_t RdyIsPublishedSeqCovered(uint64_t s) {
    return Vulkan::V2Ready::IsPublishedSeqCovered(s) ? 1 : 0;
}
void RdyPreRegImage(const uint32_t* t8, uint32_t spec, BineReadyRegisterResult* out) {
    if (!t8 || !out) return;
    std::array<u32, 8> arr{};
    std::memcpy(arr.data(), t8, sizeof(arr));
    const auto r = Vulkan::V2Ready::PreRegisterImageSlot(arr, spec);
    out->required_seq = r.required_seq;
    out->image_gen = r.image_gen;
    out->image_tag = r.image_tag;
    out->table_slot = r.table_slot;
    out->status = static_cast<uint8_t>(r.status);
}
void RdyPreRegSampler(const uint32_t* s4, uint32_t spec, BineReadyRegisterResult* out) {
    if (!s4 || !out) return;
    std::array<u32, 4> arr{};
    std::memcpy(arr.data(), s4, sizeof(arr));
    const auto r = Vulkan::V2Ready::PreRegisterSamplerSlot(arr, spec);
    out->required_seq = r.required_seq;
    out->image_gen = r.image_gen;
    out->image_tag = r.image_tag;
    out->table_slot = r.table_slot;
    out->status = static_cast<uint8_t>(r.status);
}
int32_t RdyLookupImageIdx(const uint32_t* t8, uint32_t spec, uint32_t epoch, uint32_t* out_idx) {
    if (!t8 || !out_idx) return 0;
    std::array<u32, 8> arr{};
    std::memcpy(arr.data(), t8, sizeof(arr));
    return Vulkan::V2Ready::LookupImageIndex(arr, spec, epoch, *out_idx) ? 1 : 0;
}
int32_t RdyLookupSamplerIdx(const uint32_t* s4, uint32_t spec, uint32_t epoch, uint32_t* out_idx) {
    if (!s4 || !out_idx) return 0;
    std::array<u32, 4> arr{};
    std::memcpy(arr.data(), s4, sizeof(arr));
    return Vulkan::V2Ready::LookupSamplerIndex(arr, spec, epoch, *out_idx) ? 1 : 0;
}
int32_t RdyMatchImg(const uint32_t* t8, uint16_t usage, int32_t force_degamma, uint32_t* out_spec,
                    uint8_t* out_kind, int32_t* out_is_null, char* reason_buf,
                    uint32_t reason_cap) {
    std::array<u32, 8> arr{};
    std::memcpy(arr.data(), t8, sizeof(arr));
    uint32_t spec = 0;
    uint8_t kind = 0;
    bool is_null = false;
    std::string reason;
    const bool ok = Vulkan::ShaderV2::MatchReadyImageSlot(
        arr, usage, force_degamma != 0, spec, kind, is_null, reason_buf ? &reason : nullptr);
    if (out_spec) *out_spec = spec;
    if (out_kind) *out_kind = kind;
    if (out_is_null) *out_is_null = is_null ? 1 : 0;
    if (!ok && reason_buf && reason_cap > 0) {
        const size_t n = std::min<size_t>(reason.size(), reason_cap - 1);
        std::memcpy(reason_buf, reason.data(), n);
        reason_buf[n] = '\0';
    }
    return ok ? 1 : 0;
}
int32_t RdyMatchSmp(const uint32_t* s4, uint16_t usage, uint32_t edits, uint32_t* out_spec,
                    int32_t* out_is_null, int32_t mip_bias) {
    std::array<u32, 4> arr{};
    std::memcpy(arr.data(), s4, sizeof(arr));
    uint32_t spec = 0;
    bool is_null = false;
    const bool ok = Vulkan::ShaderV2::MatchReadySamplerSlot(
        arr, usage, edits, spec, is_null, mip_bias != 0);
    if (out_spec) *out_spec = spec;
    if (out_is_null) *out_is_null = is_null ? 1 : 0;
    return ok ? 1 : 0;
}
int32_t RdyResolveBindTable(const BineReadyDescriptorBinding* b, const uint32_t* flat,
                            uint32_t flat_count, uint32_t* out_dwords8) {
    if (!b || !flat || !out_dwords8) return 0;
    Vulkan::ShaderV2::DescriptorBinding db{};
    db.binding = b->binding;
    db.kind = static_cast<Vulkan::ShaderV2::DescriptorKind>(b->kind);
    db.dwords = b->dwords;
    db.usage = b->usage;
    db.sampler_edits = b->sampler_edits;
    db.table_mask = static_cast<u8>(b->table_mask);
    db.nested_mask = static_cast<u8>(b->nested_mask);
    db.apply_scene_mip_bias = (b->apply_scene_mip_bias != 0);
    for (size_t i = 0; i < 8; ++i) {
        db.source[i] = b->source[i];
        db.table_offset[i] = b->table_offset[i];
        db.ptr_offset[i] = b->ptr_offset[i];
        db.immediate[i] = b->immediate[i];
    }
    std::array<u32, 8> dst{};
    if (!Vulkan::V2BindTables::Resolve(db, std::span<const u32>{flat, flat_count}, dst)) {
        return 0;
    }
    std::memcpy(out_dwords8, dst.data(), sizeof(dst));
    return 1;
}
int32_t RdyStageTouchesCe(uint16_t mask, const uint32_t* ud, uint32_t ud_count,
                          const uint32_t* root_bytes, uint32_t root_bytes_count) {
    return Vulkan::V2Ready::StageTouchesCe(
               mask, std::span<const u32>{ud, ud_count},
               std::span<const u32>{root_bytes, root_bytes_count})
               ? 1
               : 0;
}
int32_t RdyStageRootsBacked(uint16_t mask, const uint32_t* ud, uint32_t ud_count,
                            const uint32_t* root_bytes, uint32_t root_bytes_count) {
    return Vulkan::V2Ready::StageRootsBacked(
               mask, std::span<const u32>{ud, ud_count},
               std::span<const u32>{root_bytes, root_bytes_count})
               ? 1
               : 0;
}
void RdyNoteCeDump(uint64_t addr, const void*, uint32_t size) {
    (void)Vulkan::V2Ready::NoteCeDump(static_cast<VAddr>(addr), size);
}
int32_t RdyTouchesCeRange(uint64_t addr, uint64_t size) {
    return Vulkan::V2Ready::TouchesCeRange(static_cast<VAddr>(addr), size) ? 1 : 0;
}
void RdyTraceImageKey(const char* where, uint64_t pgm_hash, uint32_t sw_stage, uint32_t plan_slot,
                      const uint32_t* t8, uint32_t spec_key, int32_t status) {
    std::array<u32, 8> arr{};
    if (t8) std::memcpy(arr.data(), t8, sizeof(arr));
    Vulkan::V2Ready::TraceImageKey(where, pgm_hash, sw_stage, plan_slot, arr, spec_key, status);
}
void RdyTraceSamplerKey(const char* where, uint64_t pgm_hash, uint32_t sw_stage,
                        uint32_t plan_slot, const uint32_t* s4, uint32_t spec_key,
                        int32_t status) {
    std::array<u32, 4> arr{};
    if (s4) std::memcpy(arr.data(), s4, sizeof(arr));
    Vulkan::V2Ready::TraceSamplerKey(where, pgm_hash, sw_stage, plan_slot, arr, spec_key, status);
}
int32_t RdyTrapsEnabled() { return Vulkan::V2ReadyTableTraps::Enabled() ? 1 : 0; }
void RdyTrapsArm(uint64_t addr, uint64_t size) {
    Vulkan::V2ReadyTableTraps::Arm(static_cast<VAddr>(addr), size);
}
void RdyTrapsGetSummary(BineReadyTrapSummary* out) {
    if (!out) return;
    const auto s = Vulkan::V2ReadyTableTraps::GetSummary();
    out->armed = s.armed;
    out->already = s.already;
    out->skipped = s.skipped;
    out->faults = s.faults;
    out->announced = s.announced;
    out->lifts = s.lifts;
    out->waits = s.waits;
    out->wait_skips = s.wait_skips;
    out->wait_cycles = s.wait_cycles;
    out->lift_cycles = s.lift_cycles;
    out->arm_cycles = s.arm_cycles;
}
void RdyTrapsReport() { Vulkan::V2ReadyTableTraps::Report(); }
int32_t RdyCensusEnabled() { return Vulkan::V2ReadyCensus::Enabled() ? 1 : 0; }
int32_t RdyCensusUntrappedEntry() { return 1; }
void RdyCensusNoteUntrapped(uint64_t entries_ptr, uint64_t count, const char*) {
    if (!entries_ptr || count == 0) return;
    const auto* entries = reinterpret_cast<const BineReadyUntrappedEntry*>(
        static_cast<uintptr_t>(entries_ptr));
    std::vector<Vulkan::V2ReadyCensus::UntrappedEntry> tmp(static_cast<size_t>(count));
    for (size_t i = 0; i < tmp.size(); ++i) {
        tmp[i].table_addr = entries[i].table_addr;
        tmp[i].chunk_addr = entries[i].chunk_addr;
        tmp[i].pgm_hash = entries[i].pgm_hash;
        tmp[i].pgm_addr = entries[i].pgm_addr;
        tmp[i].sw_stage = entries[i].sw_stage;
        tmp[i].ud_source = entries[i].ud_source;
        tmp[i].from_lib = (entries[i].from_lib != 0);
        tmp[i].in_buffer = (entries[i].in_buffer != 0);
    }
    Vulkan::V2ReadyCensus::NoteUntrapped(tmp.data(), static_cast<uint32_t>(tmp.size()));
}
void RdyCensusNoteNoCandidate(uint64_t pgm_hash, uint32_t sw_stage, uint64_t stage_state) {
    Vulkan::V2ReadyCensus::StageLookup s{};
    s.pgm_hash = pgm_hash;
    Vulkan::V2ReadyCensus::NoteNoCandidate(stage_state, sw_stage, s, s);
}
void RdyCensusNoteNoStageHdr(uint64_t vs_pgm, uint64_t ps_pgm) {
    Vulkan::V2ReadyCensus::NoteNoStageHeader(vs_pgm, ps_pgm);
}
void RdyCensusReport() { Vulkan::V2ReadyCensus::Report(); }
void RdyCeRingRecordDump(uint64_t addr, const void* src, uint32_t size) {
    Vulkan::V2ReadyCeRing::RecordDump(static_cast<VAddr>(addr), src, size);
}
uint32_t RdyV2ModuleVersion() { return Vulkan::PipelineStore::ShaderV2ModuleVersion; }
uint64_t RdyV2TranslatorHash() { return Vulkan::PipelineStore::ShaderV2TranslatorHash(); }
uint32_t RdyUserDataBindingForStage(uint32_t sw_stage) {
    return Vulkan::ShaderV2::UserDataBinding(sw_stage);
}
uint64_t RdyGplHashColorSpec(const uint32_t* spec56) {
    std::array<u32, 56> arr{};
    if (spec56) std::memcpy(arr.data(), spec56, sizeof(arr));
    return Vulkan::GplManager::HashColorSpecConstants(arr);
}
int32_t RdyGplIsSupported(const void* gpl_manager) {
    const auto* gm = static_cast<const Vulkan::GplManager*>(gpl_manager);
    return (gm && gm->IsSupported()) ? 1 : 0;
}
int32_t RdyGplCreatePreRaster(void* gpl_manager, uint64_t device_handle, uint64_t layout_handle,
                              uint64_t cache_handle, uint64_t vs_hash, uint32_t subgroup_size,
                              const uint32_t* spirv_words, uint64_t word_count) {
    auto* gm = static_cast<Vulkan::GplManager*>(gpl_manager);
    const vk::Device dev{reinterpret_cast<VkDevice>(static_cast<uintptr_t>(device_handle))};
    if (!gm || !dev || !layout_handle || !spirv_words || word_count == 0) return 0;
    auto [res, mod] = dev.createShaderModuleUnique({
        .codeSize = word_count * sizeof(u32),
        .pCode = spirv_words,
    });
    if (res != vk::Result::eSuccess || !mod) return 0;
    const vk::PipelineLayout pipe_layout{reinterpret_cast<VkPipelineLayout>(layout_handle)};
    const vk::PipelineCache pc{reinterpret_cast<VkPipelineCache>(cache_handle)};
    const std::optional<u32> vs_sg =
        subgroup_size != 0u ? std::optional<u32>{subgroup_size} : std::nullopt;
    Vulkan::GplPreRasterKey key{};
    key.vs_hash = vs_hash;
    key.layout = pipe_layout;
    Vulkan::GplPreRasterDesc desc{};
    desc.vs_module = *mod;
    desc.vs_subgroup_size = vs_sg;
    const bool fossilize_warm = gm->IsFossilizeWarmMode();
    const bool ok = fossilize_warm ? gm->WarmPreRasterAndDestroy(key, desc, pc)
                                   : bool(gm->GetOrCreatePreRaster(key, desc, pc));

    // Also prewarm RectList auxiliary tessellation PreRaster libraries for small screen-space VS
    // modules (<= 2 vertex input locations and <= 4 varying output locations) so fullscreen
    // RectList passes hit GPL on both cold and warm cache startups without runtime compilation.
    if (ok && word_count >= 5u && word_count <= 2048u) {
        std::unordered_map<u32, u32> loc_decorations;
        std::vector<u32> in_vars;
        std::vector<u32> out_vars;
        for (uint64_t idx = 5u; idx < word_count;) {
            const u32 hdr = spirv_words[idx];
            const u32 wc = hdr >> 16;
            const u32 op = hdr & 0xFFFFu;
            if (wc == 0u || idx + wc > word_count) break;
            if (op == 71u && wc >= 4u && spirv_words[idx + 2u] == 30u) { // OpDecorate Location
                loc_decorations[spirv_words[idx + 1u]] = spirv_words[idx + 3u];
            } else if (op == 59u && wc >= 4u) { // OpVariable
                const u32 var_id = spirv_words[idx + 2u];
                const u32 storage_cls = spirv_words[idx + 3u];
                if (storage_cls == 1u) { // Input
                    in_vars.push_back(var_id);
                } else if (storage_cls == 3u) { // Output
                    out_vars.push_back(var_id);
                }
            }
            idx += wc;
        }
        u32 num_in_locs = 0;
        for (const u32 id : in_vars) {
            if (loc_decorations.contains(id)) ++num_in_locs;
        }
        std::vector<u32> out_locs;
        for (const u32 id : out_vars) {
            if (const auto it = loc_decorations.find(id);
                it != loc_decorations.end() && it->second < Shader::AbiV2::TableRowLocation) {
                out_locs.push_back(it->second);
            }
        }
        std::sort(out_locs.begin(), out_locs.end());
        out_locs.erase(std::unique(out_locs.begin(), out_locs.end()), out_locs.end());
        if (num_in_locs <= 2u && out_locs.size() <= 4u) {
            const bool forward_row = Vulkan::V2Ready::GpuFlatPrepUsable();
            const auto warm_rect_locs = [&](std::span<const u32> locs) {
                Shader::HwFragmentRuntimeInfo dummy_fs{};
                dummy_fs.num_inputs = static_cast<u32>(locs.size());
                for (size_t k = 0; k < locs.size() && k < dummy_fs.inputs.size(); ++k) {
                    dummy_fs.inputs[k].param_index = static_cast<u8>(locs[k]);
                    dummy_fs.inputs[k].is_default = false;
                }
                const auto tcs_spv = GcnV2::Spirv::EmitAuxTessShader(
                    GcnV2::Spirv::AuxTessKind::RectListTCS, dummy_fs, forward_row);
                const auto tes_spv = GcnV2::Spirv::EmitAuxTessShader(
                    GcnV2::Spirv::AuxTessKind::PassthroughTES, dummy_fs, forward_row);
                Vulkan::GplPreRasterKey rkey = key;
                rkey.tcs_hash = XXH3_64bits(tcs_spv.data(), tcs_spv.size() * sizeof(u32));
                rkey.tes_hash = XXH3_64bits(tes_spv.data(), tes_spv.size() * sizeof(u32));
                rkey.patch_control_points = 3u;
                if (gm->HasPreRaster(rkey)) return;
                auto [r1, m1] = dev.createShaderModuleUnique({
                    .codeSize = tcs_spv.size() * sizeof(u32),
                    .pCode = tcs_spv.data(),
                });
                auto [r2, m2] = dev.createShaderModuleUnique({
                    .codeSize = tes_spv.size() * sizeof(u32),
                    .pCode = tes_spv.data(),
                });
                if (r1 == vk::Result::eSuccess && m1 && r2 == vk::Result::eSuccess && m2) {
                    Vulkan::GplPreRasterDesc rdesc = desc;
                    rdesc.tcs_module = *m1;
                    rdesc.tes_module = *m2;
                    if (fossilize_warm) {
                        (void)gm->WarmPreRasterAndDestroy(rkey, rdesc, pc);
                    } else {
                        (void)gm->GetOrCreatePreRaster(rkey, rdesc, pc);
                    }
                }
            };
            warm_rect_locs({});
            if (!out_locs.empty()) {
                warm_rect_locs(out_locs);
            }
        }
    }
    return ok ? 1 : 0;
}
int32_t RdyGplCreateFragment(void* gpl_manager, uint64_t device_handle, uint64_t layout_handle,
                             uint64_t cache_handle, uint64_t fs_hash, uint64_t color_spec_hash,
                             uint32_t subgroup_size, int32_t sample_shading_enable,
                             const uint32_t* spec56, const uint32_t* spirv_words,
                             uint64_t word_count) {
    auto* gm = static_cast<Vulkan::GplManager*>(gpl_manager);
    const vk::Device dev{reinterpret_cast<VkDevice>(static_cast<uintptr_t>(device_handle))};
    if (!gm || !dev || !layout_handle || !spirv_words || word_count == 0) return 0;
    auto [res, mod] = dev.createShaderModuleUnique({
        .codeSize = word_count * sizeof(u32),
        .pCode = spirv_words,
    });
    if (res != vk::Result::eSuccess || !mod) return 0;
    Vulkan::GplFragmentShaderKey key{};
    key.fs_hash = fs_hash;
    key.color_spec_hash = color_spec_hash;
    key.layout = vk::PipelineLayout{reinterpret_cast<VkPipelineLayout>(layout_handle)};
    key.rasterization_samples = vk::SampleCountFlagBits::e1;
    key.sample_shading_enable = (sample_shading_enable != 0);
    // ShaderScanner passes color_spec_hash == 0 for dynamic-spec Ready FS libraries
    // (BB_GPL_FS_DYNAMIC_SPEC=1) and a non-zero hash for static-spec FS libraries.
    // Match runtime BuildWithGpl (pSpecializationInfo == nullptr when dynamic spec is on)
    // so DriverPcache and GplManager keys agree bit-for-bit.
    key.has_spec_constants = (color_spec_hash != 0ull);
    Vulkan::GplFragmentShaderDesc desc{};
    desc.fs_module = *mod;
    desc.fs_subgroup_size = subgroup_size != 0u ? std::optional<u32>{subgroup_size} : std::nullopt;
    if (spec56) std::memcpy(desc.spec_values.data(), spec56, sizeof(desc.spec_values));
    const vk::PipelineCache pc{reinterpret_cast<VkPipelineCache>(cache_handle)};
    if (gm->IsFossilizeWarmMode()) {
        return gm->WarmFragmentShaderAndDestroy(key, desc, pc) ? 1 : 0;
    }
    return bool(gm->GetOrCreateFragmentShader(key, desc, pc)) ? 1 : 0;
}
int32_t RdySpirvCacheDefaultPath(char* out_buf, uint32_t cap) {
    if (!out_buf || cap == 0) return 0;
    const std::string p = Vulkan::ShaderV2::GplSpirvCache::DefaultPath().string();
    const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(p.size()), cap - 1);
    std::memcpy(out_buf, p.data(), n);
    out_buf[n] = '\0';
    return static_cast<int32_t>(n);
}
int32_t RdySpirvCacheIsValid(const char* path, uint32_t ver, uint64_t thash, uint64_t rflags,
                             uint64_t fp) {
    const Vulkan::ShaderV2::GplStateCacheKey k{
        .v2_module_version = ver,
        .reserved = 0,
        .translator_hash = thash,
        .ready_flags = rflags,
        .game_scan_fingerprint = fp,
    };
    return Vulkan::ShaderV2::GplSpirvCache::IsHeaderValid(path ? path : "", k) ? 1 : 0;
}
int32_t RdySpirvCacheLoad(const char* path, uint32_t ver, uint64_t thash, uint64_t rflags,
                          uint64_t fp, BineSpirvCacheEntrySinkFn sink, void* ctx) {
    const Vulkan::ShaderV2::GplStateCacheKey k{
        .v2_module_version = ver,
        .reserved = 0,
        .translator_hash = thash,
        .ready_flags = rflags,
        .game_scan_fingerprint = fp,
    };
    std::vector<Vulkan::ShaderV2::GplSpirvCacheEntry> entries;
    if (!Vulkan::ShaderV2::GplSpirvCache::Load(path ? path : "", k, entries)) return 0;
    if (sink) {
        for (const auto& e : entries) {
            sink(ctx, e.stage, e.sample_shading_enable ? 1 : 0, e.has_spec_constants ? 1 : 0,
                 e.pgm_hash, e.stage_state_hash, e.subgroup_size, e.spec_values.data(),
                 e.spirv.data(), e.spirv.size());
        }
    }
    return 1;
}
int32_t RdySpirvCacheSave(const char* path, uint32_t ver, uint64_t thash, uint64_t rflags,
                          uint64_t fp, uint64_t entry_count,
                          int32_t (*read_entry)(void*, uint64_t, uint8_t*, int32_t*, int32_t*,
                                                uint64_t*, uint64_t*, uint32_t*, uint32_t*,
                                                const uint32_t**, uint64_t*),
                          void* ctx) {
    if (!read_entry) return 0;
    std::vector<Vulkan::ShaderV2::GplSpirvCacheEntry> entries(entry_count);
    for (uint64_t i = 0; i < entry_count; ++i) {
        int32_t ss = 0, hs = 0;
        const uint32_t* spv = nullptr;
        uint64_t words = 0;
        if (!read_entry(ctx, i, &entries[i].stage, &ss, &hs, &entries[i].pgm_hash,
                        &entries[i].stage_state_hash, &entries[i].subgroup_size,
                        entries[i].spec_values.data(), &spv, &words)) {
            return 0;
        }
        entries[i].sample_shading_enable = (ss != 0);
        entries[i].has_spec_constants = (hs != 0);
        if (spv && words) entries[i].spirv.assign(spv, spv + words);
    }
    const Vulkan::ShaderV2::GplStateCacheKey k{
        .v2_module_version = ver,
        .reserved = 0,
        .translator_hash = thash,
        .ready_flags = rflags,
        .game_scan_fingerprint = fp,
    };
    return Vulkan::ShaderV2::GplSpirvCache::Save(path ? path : "", k, entries) ? 1 : 0;
}
uint64_t RdyStageStateHash(uint64_t base_stage_hash, uint64_t pgm_hash, uint32_t sw_stage,
                           uint32_t subgroup_size, uint32_t page_shift, int32_t allow_images,
                           int32_t verify, int32_t scene_mip_bias, int32_t multistage,
                           int32_t flat_only, int32_t stage_flags) {
    u64 state = base_stage_hash;
    state ^= (stage_flags & 1) != 0 ? (1ull << 63) : 0ull;
    // Low bits encode FloatModesHash. Unified synthesis also supplies the buffer count.
    const u32 packed = u32(stage_flags);
    const bool unified = BbToggle::GplUnifySynthEnabled();
    state = HashCombine(state, u64((packed >> 1) & 0x7fffu));
    state = HashCombine(state, unified ? u64(packed >> 16) : 0ull);
    state = HashCombine(state, 0ull);
    if (sw_stage == u32(Shader::SwStage::Fragment)) {
        state = Vulkan::ShaderV2::BindlessStageStateForFragment(pgm_hash, state);
    }
    state = HashCombine(state, u64(subgroup_size));
    return Vulkan::V2Ready::StageState(state, page_shift, allow_images != 0, verify != 0,
                                       scene_mip_bias != 0, multistage != 0, flat_only != 0);
}
uint64_t RdyGplPrecompilePipelines(
    void* gpl_manager, uint64_t device_handle, uint64_t layout_handle, uint64_t cache_handle,
    uint32_t v2_module_version, uint64_t translator_hash, uint64_t ready_flags,
    uint64_t game_scan_fingerprint, uint32_t num_threads, const volatile int32_t* stop_flag,
    BineSpirvLookupFn spirv_lookup, void* spirv_ctx, uint64_t* out_loaded,
    uint64_t* out_skipped) {
    if (out_loaded) *out_loaded = 0;
    if (out_skipped) *out_skipped = 0;
    auto* gm = static_cast<Vulkan::GplManager*>(gpl_manager);
    const vk::Device dev{reinterpret_cast<VkDevice>(static_cast<uintptr_t>(device_handle))};
    const vk::PipelineLayout layout{
        reinterpret_cast<VkPipelineLayout>(static_cast<uintptr_t>(layout_handle))};
    const vk::PipelineCache pc{
        reinterpret_cast<VkPipelineCache>(static_cast<uintptr_t>(cache_handle))};
    if (!gm || !gm->IsSupported() || !gm->RetainsLtoInfo() || !dev || !layout || !spirv_lookup) {
        return 0;
    }

    const Vulkan::ShaderV2::GplStateCacheKey key{
        .v2_module_version = v2_module_version,
        .reserved = 0,
        .translator_hash = translator_hash,
        .ready_flags = ready_flags,
        .game_scan_fingerprint = game_scan_fingerprint,
    };
    auto& pcache = Vulkan::GplPipelineStateCache::Global();
    if (pcache.Count() == 0) {
        pcache.Load(Vulkan::GplPipelineStateCache::DefaultPath(), key);
    }
    std::vector<Vulkan::GplPipelineStateEntry> entries = pcache.AllEntries();
    if (out_loaded) *out_loaded = static_cast<u64>(entries.size());
    if (entries.empty()) {
        return 0;
    }

    struct ModKey {
        u8 stage;
        u64 pgm_hash;
        u64 stage_state_hash;
        u32 subgroup_size;
        bool operator==(const ModKey&) const noexcept = default;
    };
    struct ModKeyHash {
        size_t operator()(const ModKey& k) const noexcept {
            size_t h = std::hash<u64>{}(k.pgm_hash);
            h ^= std::hash<u64>{}(k.stage_state_hash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= (u64(k.subgroup_size) << 8) | k.stage;
            return h;
        }
    };

    std::mutex mod_mutex;
    std::unordered_map<ModKey, vk::UniqueShaderModule, ModKeyHash> mod_cache;
    auto get_or_create_module = [&](u8 stage, u64 pgm_hash, u64 state_hash,
                                    u32 subgroup_size) -> vk::ShaderModule {
        const ModKey mk{stage, pgm_hash, state_hash, subgroup_size};
        {
            std::scoped_lock lk{mod_mutex};
            if (const auto it = mod_cache.find(mk); it != mod_cache.end()) {
                return *it->second;
            }
        }
        uint64_t word_count = 0;
        const uint32_t* words =
            spirv_lookup(spirv_ctx, stage, pgm_hash, state_hash, subgroup_size, &word_count);
        if (!words || word_count == 0) {
            return {};
        }
        auto [res, mod] = dev.createShaderModuleUnique({
            .codeSize = word_count * sizeof(u32),
            .pCode = words,
        });
        if (res != vk::Result::eSuccess || !mod) {
            return {};
        }
        std::scoped_lock lk{mod_mutex};
        auto [it, inserted] = mod_cache.emplace(mk, std::move(mod));
        return *it->second;
    };

    const u32 threads = std::max<u32>(1u, std::min<u32>(num_threads, static_cast<u32>(entries.size())));
    std::atomic<size_t> next_idx{0};
    std::atomic<u64> compiled{0};
    std::atomic<u64> skipped{0};

    auto worker = [&] {
#ifndef _WIN32
        setpriority(PRIO_PROCESS, 0, 10);
#endif
        for (;;) {
            if (stop_flag && *stop_flag != 0) {
                break;
            }
            const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= entries.size()) {
                break;
            }
            const auto& e = entries[idx];
            Vulkan::GplPreRasterKey pr_key = e.pr_key;
            pr_key.layout = layout;
            Vulkan::GplFragmentShaderKey fs_key = e.fs_key;
            fs_key.layout = layout;
            const Vulkan::GplFullPipelineKey full_key{e.vi_key, pr_key, fs_key, e.fo_key};
            if (gm->FindOptimized(full_key)) {
                continue;
            }

            const vk::ShaderModule vs_mod = get_or_create_module(
                1, e.vs_pgm_hash, e.vs_stage_state_hash, e.vs_subgroup_size);
            const vk::ShaderModule fs_mod = get_or_create_module(
                0, e.fs_pgm_hash, e.fs_stage_state_hash, e.fs_subgroup_size);
            if (!vs_mod || !fs_mod) {
                skipped.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            const Vulkan::GplPreRasterDesc pr_desc{
                .vs_module = vs_mod,
                .vs_subgroup_size = e.vs_subgroup_size != 0u
                                        ? std::optional<u32>{e.vs_subgroup_size}
                                        : std::nullopt,
            };
            Vulkan::GplFragmentShaderDesc fs_desc{
                .fs_module = fs_mod,
                .fs_subgroup_size = e.fs_subgroup_size != 0u
                                        ? std::optional<u32>{e.fs_subgroup_size}
                                        : std::nullopt,
                .spec_values = e.fs_spec_values,
            };

            const vk::Pipeline vi_lib = gm->GetOrCreateVertexInput(e.vi_key, pc);
            const vk::Pipeline pr_lib = gm->GetOrCreatePreRaster(pr_key, pr_desc, pc);
            const vk::Pipeline fs_lib = gm->GetOrCreateFragmentShader(fs_key, fs_desc, pc);
            const vk::Pipeline fo_lib = gm->GetOrCreateFragmentOutput(e.fo_key, e.fo_desc, pc);
            if (!vi_lib || !pr_lib || !fs_lib || !fo_lib) {
                skipped.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            vk::UniquePipeline opt_pipe =
                gm->LinkOptimized(vi_lib, pr_lib, fs_lib, fo_lib, layout, pc);
            if (opt_pipe) {
                gm->StoreOptimized(full_key,
                                   std::make_shared<vk::UniquePipeline>(std::move(opt_pipe)));
                compiled.fetch_add(1, std::memory_order_relaxed);
            } else {
                skipped.fetch_add(1, std::memory_order_relaxed);
            }
        }
    };

    std::vector<std::thread> workers;
    if (threads > 1) {
        workers.reserve(threads - 1);
        for (u32 i = 1; i < threads; ++i) {
            workers.emplace_back(worker);
        }
    }
    worker();
    for (auto& w : workers) {
        w.join();
    }
    if (out_skipped) *out_skipped = skipped.load(std::memory_order_relaxed);
    return compiled.load(std::memory_order_relaxed);
}

// ---- BineGameVkDirectOps ----
int32_t g_gvd_enabled_flag{0};
int32_t g_gvd_hook_direct_flag{0};
Vulkan::GameVkDirect::RecordedSpan g_cp_active_span;
bool g_cp_active_span_used{false};

void FillSpanInfo(const Vulkan::GameVkDirect::RecordedSpan& span, BineGvdSpanInfo* out) {
    if (!out) return;
    out->dwords = span.dwords;
    out->draws = span.draws;
    out->has_target_hint_reg = span.has_target_hint_reg ? 1u : 0u;
    out->has_index_base = span.has_index_base ? 1u : 0u;
    out->final_index_base = span.final_index_base;
    out->has_index_type = span.has_index_type ? 1u : 0u;
    out->final_index_type = span.final_index_type;
    out->has_num_instances = span.has_num_instances ? 1u : 0u;
    out->final_num_instances = span.final_num_instances;
    out->delta_count = static_cast<uint32_t>(span.final_regs_delta.size());
    out->preamble_delta_count = static_cast<uint32_t>(span.preamble_regs_delta.size());
    out->deltas = reinterpret_cast<const BineGvdRegDelta*>(span.final_regs_delta.data());
    out->preamble_deltas =
        reinterpret_cast<const BineGvdRegDelta*>(span.preamble_regs_delta.data());
}
int32_t GvdEnabled() { return Vulkan::GameVkDirect::Enabled() ? 1 : 0; }
int32_t GvdVerifyMode() { return Vulkan::GameVkDirect::VerifyMode() ? 1 : 0; }
int32_t GvdReportEnabled() { return Vulkan::GameVkDirect::ReportEnabled() ? 1 : 0; }
int32_t GvdOnDemandAdmit() { return Vulkan::GameVkDirect::OnDemandAdmitEnabled() ? 1 : 0; }
int32_t GvdHookDirectEnabled() { return Vulkan::GameVkDirect::HookDirectEnabled() ? 1 : 0; }
int32_t GvdHookDirectOn() { return Vulkan::GameVkDirect::HookDirectOn() ? 1 : 0; }
int32_t GvdOccBatchEnabled() { return Vulkan::GameVkDirect::OcclusionBatchEnabled() ? 1 : 0; }
int32_t GvdShadowSkipEnabled() { return Vulkan::GameVkDirect::ShadowSkipEnabled() ? 1 : 0; }
int32_t GvdIdleFlushEnabled() { return Vulkan::GameVkIdleFlushEnabled() ? 1 : 0; }
int32_t GvdRangeSkipEnabled() { return Vulkan::GameVkDirect::RangeSkipEnabled() ? 1 : 0; }
int32_t GvdOnSubmitGfx(uint64_t addr, const uint32_t* words, uint32_t dwords,
                       uint64_t submit_stamp, void** out_direct_spans) {
    Vulkan::GameVkDirect::SubmitSpanListPtr spans;
    const auto cov = Vulkan::GameVkDirect::OnSubmitGfx(
        addr, dwords, words, submit_stamp, out_direct_spans != nullptr ? &spans : nullptr);
    if (out_direct_spans != nullptr) {
        *out_direct_spans = spans.release();
    }
    return cov.all_covered ? 1 : 0;
}
void* GvdTryTakeSubmitSpan(void* span_list_ptr, uint32_t* next_idx, uint32_t cur_off,
                           const uint32_t* packets, uint32_t max_dwords,
                           BineGvdSpanInfo* out_info) {
    if (!span_list_ptr || !next_idx) return nullptr;
    auto* list = static_cast<Vulkan::GameVkDirect::SubmitSpanList*>(span_list_ptr);
    const bool pool_opt = Vulkan::GameVkDirect::SpanPoolOptEnabled();
    auto* slot = !g_cp_active_span_used
                     ? (g_cp_active_span_used = true, &g_cp_active_span)
                     : (pool_opt ? Vulkan::GameVkDirect::AcquireHeapSpan()
                                 : new Vulkan::GameVkDirect::RecordedSpan());
    if (!pool_opt) {
        *slot = {};
    }
    if (!Vulkan::GameVkDirect::TryTakeSubmitSpan(*list, *next_idx, cur_off, packets, max_dwords,
                                                 *slot)) {
        if (slot == &g_cp_active_span) {
            g_cp_active_span_used = false;
        } else if (pool_opt) {
            Vulkan::GameVkDirect::RecycleHeapSpan(slot);
        } else {
            delete slot;
        }
        return nullptr;
    }
    FillSpanInfo(*slot, out_info);
    return slot;
}
uint32_t GvdFastPacketsStopOff(void* span_list_ptr, uint32_t* next_idx, uint32_t cur_off,
                                 uint32_t max_dwords) {
    if (!span_list_ptr || !next_idx) return max_dwords;
    const auto& entries =
        static_cast<const Vulkan::GameVkDirect::SubmitSpanList*>(span_list_ptr)->entries;
    while (*next_idx < entries.size() && entries[*next_idx].start_off < cur_off) {
        ++(*next_idx);
    }
    if (*next_idx < entries.size()) {
        const u32 off = entries[*next_idx].start_off;
        if (off >= cur_off && off < max_dwords) {
            return off;
        }
    }
    return max_dwords;
}
void GvdReleaseSpanList(void* span_list_ptr) {
    delete static_cast<Vulkan::GameVkDirect::SubmitSpanList*>(span_list_ptr);
}
int32_t GvdProfileEnabled() { return Vulkan::GameVkDirect::ProfileEnabled() ? 1 : 0; }
void GvdNoteProfSample(uint32_t bucket, uint64_t ns) {
    if (!BineVkProf::NotePm4Sample(bucket, ns)) {
        Vulkan::GameVkDirect::NoteProfSample(
            static_cast<Vulkan::GameVkDirect::DirectProf>(bucket), ns);
    }
}
void* GvdTryTakeSpan(uint64_t start_addr, const uint32_t* packets, uint32_t max_dwords,
                     uint64_t submit_stamp, BineGvdSpanInfo* out_info) {
    const bool pool_opt = Vulkan::GameVkDirect::SpanPoolOptEnabled();
    auto* slot = !g_cp_active_span_used
                     ? (g_cp_active_span_used = true, &g_cp_active_span)
                     : (pool_opt ? Vulkan::GameVkDirect::AcquireHeapSpan()
                                 : new Vulkan::GameVkDirect::RecordedSpan());
    if (!pool_opt) {
        *slot = {};
    }
    if (!Vulkan::GameVkDirect::TryTakeSpan(start_addr, packets, max_dwords, *slot, submit_stamp)) {
        if (slot == &g_cp_active_span) {
            g_cp_active_span_used = false;
        } else if (pool_opt) {
            Vulkan::GameVkDirect::RecycleHeapSpan(slot);
        } else {
            delete slot;
        }
        return nullptr;
    }
    FillSpanInfo(*slot, out_info);
    return slot;
}
int32_t GvdTryExecuteSpan(void* rast, void* cp, uint32_t* regs, uint32_t reg_count, void* span_ptr,
                          BineGvdSpanInfo* out_info) {
    if (!rast || !cp || !regs || !span_ptr || reg_count < Gcn::Regs::NumRegs) return 0;
    auto& span = *static_cast<Vulkan::GameVkDirect::RecordedSpan*>(span_ptr);
    const bool ok = Vulkan::GameVkDirect::TryExecuteSpan(
        *AsRast(rast), *static_cast<BbCp::CommandProcessor*>(cp),
        *reinterpret_cast<Gcn::Regs*>(regs), span);
    if (ok) FillSpanInfo(span, out_info);
    return ok ? 1 : 0;
}
void GvdReleaseUnusedSpan(void* span_ptr) {
    if (!span_ptr) return;
    auto* span = static_cast<Vulkan::GameVkDirect::RecordedSpan*>(span_ptr);
    Vulkan::GameVkDirect::ReleaseUnusedSpan(*span);
    if (Vulkan::GameVkDirect::SpanPoolOptEnabled()) {
        if (span == &g_cp_active_span) {
            span->ResetForReuse();
            g_cp_active_span_used = false;
        } else {
            Vulkan::GameVkDirect::RecycleHeapSpan(span);
        }
        return;
    }
    *span = {};
    if (span == &g_cp_active_span) {
        g_cp_active_span_used = false;
    } else {
        delete span;
    }
}
void GvdVerifyArm(const void* span_ptr, const uint32_t* end) {
    if (span_ptr) {
        Vulkan::GameVkDirect::VerifyArm(
            *static_cast<const Vulkan::GameVkDirect::RecordedSpan*>(span_ptr), end);
    }
}
void GvdVerifyCheck(const uint32_t* at, const uint32_t* regs, uint32_t reg_count) {
    if (regs && reg_count >= Gcn::Regs::NumRegs) {
        Vulkan::GameVkDirect::VerifyCheck(at, *reinterpret_cast<const Gcn::Regs*>(regs));
    }
}
int32_t GvdVerifyArmed() { return Vulkan::GameVkDirect::VerifyArmed() ? 1 : 0; }
void GvdObserveDcbRange(uint64_t p, uint64_t b, uint64_t e, uint64_t c) {
    Vulkan::GameVkDirect::ObserveDcbRange(p, b, e, c);
}
void GvdObserveDcbDraw(uint64_t p, uint32_t m, uint64_t b, uint64_t e, uint64_t c, uint64_t ia,
                       uint32_t ic, uint32_t io) {
    Vulkan::GameVkDirect::ObserveDcbDraw(p, m, b, e, c, ia, ic, io);
}
void GvdObserveRunAnchor(const uint32_t* cmd) { Vulkan::GameVkDirect::ObserveRunAnchor(cmd); }
void GvdCloseAddrSpan(const uint32_t* cmd) { Vulkan::GameVkDirect::CloseAddrSpan(cmd); }
void GvdCloseDcbSpan(uint64_t dcb, uint32_t, uint32_t) {
    Vulkan::GameVkDirect::CloseDcbSpan(dcb);
}
void GvdNoteFastPackets(uint32_t d) { Vulkan::GameVkDirect::NoteDcbDwordsFastPackets(d); }
void GvdNoteNonDraw(uint32_t d) { Vulkan::GameVkDirect::NoteDcbDwordsNonDraw(d); }
void GvdNoteSkipped(uint32_t d) { Vulkan::GameVkDirect::NoteDcbDwordsSkipped(d); }
void GvdSubmitCoverage() {}
void GvdNoteShadowSubmit(uint64_t skipped, uint64_t) {
    Vulkan::GameVkDirect::NoteShadowSubmit(skipped != 0);
}
int32_t GvdConsumeRecordedDrawShadow(uint64_t, uint64_t, uint64_t packet, const uint32_t*, uint32_t) {
    return Vulkan::GameVkDirect::ConsumeRecordedDrawForShadow(packet) ? 1 : 0;
}
void GvdObserveImportedDraw(const uint32_t* cmdbuf, uint32_t op, uint32_t index_count,
                            uint64_t index_arg, uint32_t flags) {
    Vulkan::GameVkDirect::ObserveImportedDraw(cmdbuf, op, index_count, index_arg, flags);
}
int32_t GvdIsNoOpDmaData(uint64_t, uint64_t, uint32_t) { return 0; }
int32_t GvdIsNonOccEvent(uint32_t) { return 0; }
void GvdHookSetReg(uint64_t d, uint32_t pb, uint32_t rw, uint32_t v, uint32_t hid) {
    Vulkan::GameVkDirect::ObserveHookSetReg(d, pb, rw, v, hid);
}
void GvdHookSetRegPair(uint64_t d, uint32_t pb, uint32_t fw, uint32_t v0, uint32_t v1,
                       uint32_t hid) {
    Vulkan::GameVkDirect::ObserveHookSetRegPair(d, pb, fw, v0, v1, hid);
}
void GvdHookSetUd(uint64_t d, uint32_t pb, uint32_t st, uint32_t ss, uint32_t c,
                  const uint32_t* v, uint32_t hid) {
    Vulkan::GameVkDirect::ObserveHookSetUserData(d, pb, st, ss, c, v, hid);
}
void GvdHookSetPtrUd(uint64_t d, uint32_t st, uint32_t ss, uint64_t ptr) {
    Vulkan::GameVkDirect::ObserveHookSetPointerInUserData(d, st, ss, ptr);
}
void GvdHookSetVs(uint64_t d, const uint32_t* r, uint32_t m, int32_t upd) {
    if (upd == BbCp::GnmDirect::ShaderMode::kEmbedded) {
        Vulkan::GameVkDirect::ObserveHookSetEmbeddedVsShader(d, r);
        return;
    }
    Vulkan::GameVkDirect::ObserveHookSetVsShader(d, r, m, upd != 0);
}
void GvdHookSetPs(uint64_t d, const uint32_t* r, int32_t upd, int32_t sdk350, uint32_t pb) {
    if (upd == BbCp::GnmDirect::ShaderMode::kEmbedded) {
        Vulkan::GameVkDirect::ObserveHookSetEmbeddedPsShader(d, r, pb);
        return;
    }
    Vulkan::GameVkDirect::ObserveHookSetPsShader(d, r, upd != 0, sdk350 != 0, pb);
}
void GvdHookSetEs(uint64_t d, const uint32_t* r, uint32_t m, int32_t subkind) {
    using Sub = BbCp::GnmDirect::EsHookSubkind;
    if (subkind == int32_t(Sub::SetGsShader) || subkind == int32_t(Sub::UpdateGsShader)) {
        Vulkan::GameVkDirect::ObserveHookSetGsShader(d, r, subkind == int32_t(Sub::UpdateGsShader));
        return;
    }
    Vulkan::GameVkDirect::ObserveHookSetEsShader(d, r, m);
}
void GvdHookSetHs(uint64_t d, const uint32_t* r, uint32_t cfg, int32_t upd) {
    Vulkan::GameVkDirect::ObserveHookSetHsShader(d, r, cfg, upd != 0);
}
void GvdHookSetLs(uint64_t d, const uint32_t* r, uint32_t m, int32_t) {
    Vulkan::GameVkDirect::ObserveHookSetLsShader(d, r, m);
}
void GvdHookSetRt(uint64_t d, uint32_t slot, const uint32_t* r, uint32_t sdk) {
    Vulkan::GameVkDirect::ObserveHookSetRenderTarget(d, slot, r, sdk);
}
void GvdHookSetDrt(uint64_t d, const uint32_t* r) {
    Vulkan::GameVkDirect::ObserveHookSetDepthRenderTarget(d, r);
}
void GvdHookSetIb(uint64_t d, uint64_t a) { Vulkan::GameVkDirect::ObserveHookSetIndexBuffer(d, a); }
void GvdHookSetIndexSize(uint64_t d, uint32_t s) {
    Vulkan::GameVkDirect::ObserveHookSetIndexSize(d, s);
}
void GvdHookSetBlendColor(uint64_t d, uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    Vulkan::GameVkDirect::ObserveHookSetBlendColor(d, r, g, b, a);
}
void GvdHookSetViewport(uint64_t d, uint32_t id, uint32_t dmin, uint32_t dmax, const uint32_t* scale3,
                        const uint32_t* offset3) {
    Vulkan::GameVkDirect::ObserveHookSetViewport(d, id, dmin, dmax, scale3, offset3);
}
void GvdHookSetNumInst(uint64_t d, uint32_t c) {
    Vulkan::GameVkDirect::ObserveHookSetNumInstances(d, c);
}
void GvdHookSetPred(uint64_t d, uint32_t op) { Vulkan::GameVkDirect::ObserveHookSetPredication(d, op); }
void GvdHookAlloc(uint64_t d, uint32_t b, uint32_t a) {
    Vulkan::GameVkDirect::ObserveHookAllocate(d, b, a);
}
void GvdHookAdvRaw(uint64_t d, uint32_t pb, uint32_t hid) {
    Vulkan::GameVkDirect::ObserveHookAdvanceRaw(d, pb, hid);
}

// ---- BineRenderHostOps ----
void RndPresenterCreate(void* cp_opaque) {
    if (g_window && !g_host_presenter) {
        g_host_presenter = std::make_unique<Vulkan::Presenter>(
            *g_window, static_cast<BbCp::CommandProcessor*>(cp_opaque));
    }
}
void RndPresenterDestroy() { g_host_presenter.reset(); }
int32_t RndPresenterHdrSupported() {
    return (g_host_presenter && g_host_presenter->IsHDRSupported()) ? 1 : 0;
}
void RndPresenterSetHdr(int32_t e) {
    if (g_host_presenter) g_host_presenter->SetHDR(e != 0);
}
void RndPresenterSetGamma(float g) {
    if (g_host_presenter) g_host_presenter->SetGamma(g);
}
void RndPresenterRegVo(const BineVoBufferGroup* group, uint64_t cpu_addr) {
    if (!g_host_presenter || !group) return;
    BbVideoOut::BufferAttributeGroup g{};
    g.is_occupied = (group->is_occupied != 0);
    g.attrib.pixel_format = static_cast<BbVideoOut::PixelFormat>(group->pixel_format);
    g.attrib.tiling_mode = static_cast<BbVideoOut::TilingMode>(group->tiling_mode);
    g.attrib.aspect_ratio = group->aspect_ratio;
    g.attrib.width = group->width;
    g.attrib.height = group->height;
    g.attrib.pitch_in_pixel = group->pitch_in_pixel;
    g.attrib.option = group->option;
    g_host_presenter->RegisterVideoOutSurface(g, static_cast<VAddr>(cpu_addr));
}
void* RndPresenterPrepBlank(int32_t clear_to_black) {
    return g_host_presenter ? g_host_presenter->PrepareBlankFrame(clear_to_black != 0) : nullptr;
}
void* RndPresenterPrepFrame(const BineVoBufferGroup* group, uint64_t cpu_addr) {
    if (!g_host_presenter || !group) return nullptr;
    BbVideoOut::BufferAttributeGroup g{};
    g.is_occupied = (group->is_occupied != 0);
    g.attrib.pixel_format = static_cast<BbVideoOut::PixelFormat>(group->pixel_format);
    g.attrib.tiling_mode = static_cast<BbVideoOut::TilingMode>(group->tiling_mode);
    g.attrib.aspect_ratio = group->aspect_ratio;
    g.attrib.width = group->width;
    g.attrib.height = group->height;
    g.attrib.pitch_in_pixel = group->pitch_in_pixel;
    g.attrib.option = group->option;
    return g_host_presenter->PrepareFrame(g, static_cast<VAddr>(cpu_addr));
}
void RndPresenterPresent(void* frame, int32_t reuse, int32_t game_frame) {
    if (g_host_presenter) {
        g_host_presenter->Present(static_cast<Vulkan::Frame*>(frame), reuse != 0, game_frame != 0);
    }
}
void RndPresenterWaitRendered(void* frame) {
    if (g_host_presenter) {
        g_host_presenter->WaitRendered(static_cast<Vulkan::Frame*>(frame));
    }
}
void RndRastDraw(void* r, int32_t idx, uint32_t off, void* prep, uint64_t addr, uint64_t stamp,
                 const uint32_t*, uint32_t) {
    if (r) {
        AsRast(r)->Draw(idx != 0, off, static_cast<const Vulkan::PreparedDraw*>(prep), addr, stamp);
    }
}
void RndRastDrawInd(void* r, int32_t idx, uint64_t arg, uint32_t off, uint32_t stride, uint32_t max_c,
                    uint64_t cnt_addr, uint16_t v_sgpr, uint16_t i_sgpr, uint64_t gaddr,
                    uint64_t stamp) {
    if (r) {
        AsRast(r)->DrawIndirect(idx != 0, static_cast<VAddr>(arg), off, stride, max_c,
                                static_cast<VAddr>(cnt_addr), v_sgpr, i_sgpr, gaddr, stamp);
    }
}
void RndRastDisp(void* r, const uint32_t*, uint32_t) {
    if (r) AsRast(r)->DispatchDirect();
}
void RndRastDispInd(void* r, uint64_t addr, uint32_t off, uint32_t sz, const uint32_t*, uint32_t) {
    if (r) AsRast(r)->DispatchIndirect(static_cast<VAddr>(addr), off, sz);
}
void RndRastDrain(void* r, uint32_t reason) {
    if (r) AsRast(r)->DrainDrawPipe(reason);
}
int32_t RndRastRunInOrder(void* r, BineRastInOrderTaskFn task, const void* data, uint64_t size,
                          uint64_t toggle_bit, int32_t reads_guest) {
    if (!r || !task) return 0;
    // Task pointers cast cleanly because BineRastInOrderTaskFn takes (void*, const uint8_t*) and
    // Vulkan::Rasterizer::OrderedTask takes (Vulkan::Rasterizer&, const u8*).
    return AsRast(r)->RunInOrder(reinterpret_cast<Vulkan::Rasterizer::OrderedTask>(task), data,
                                 static_cast<u32>(size), toggle_bit, reads_guest != 0)
               ? 1
               : 0;
}
void RndRastSignalAfterGpu(void* r, BineRastSignalCallbackFn fn, void* ctx, void (*destroy)(void*),
                           uint64_t waddr, uint64_t wval, uint32_t wbytes) {
    if (!r || !fn) return;
    struct Holder {
        BineRastSignalCallbackFn fn;
        void* ctx;
        void (*destroy)(void*);
    };
    auto shared = std::shared_ptr<Holder>(new Holder{fn, ctx, destroy}, [](Holder* h) {
        if (h->destroy && h->ctx) h->destroy(h->ctx);
        delete h;
    });
    AsRast(r)->SignalAfterGpu([shared] { shared->fn(shared->ctx); }, static_cast<VAddr>(waddr), wval);
    (void)wbytes;
}
void RndRastFlush(void* r) { if (r) (void)AsRast(r)->Flush(); }
void RndRastFinish(void* r) { if (r) AsRast(r)->Finish(); }
void RndRastOnSubmit(void* r) {
    if (r) AsRast(r)->OnSubmit(BbStats::started_submit_stamp.load(std::memory_order_acquire));
}
void RndRastSubmitSignals(void* r) { if (r) AsRast(r)->SubmitForSignals(); }
void RndRastReqSignalFlush(void* r) { if (r) AsRast(r)->RequestSignalFlush(); }
int32_t RndRastPipeSignals(void* r) { return (r && AsRast(r)->PipeSignals()) ? 1 : 0; }
int32_t RndRastHasUnsubSignals(void* r) { return (r && AsRast(r)->HasUnsubmittedSignals()) ? 1 : 0; }
int32_t RndRastDrawPipeIdle(void* r) { return (r && AsRast(r)->DrawPipeIdle()) ? 1 : 0; }
uint64_t RndRastDrawPipeHead(void* r) { return r ? AsRast(r)->DrawPipeHead() : 0ull; }
int32_t RndRastDrawPipeReached(void* r, uint64_t pos) {
    return (!r || AsRast(r)->DrawPipeReached(pos)) ? 1 : 0;
}
void RndRastDescSignals(void* r, char* out, uint32_t cap) {
    if (!out || cap == 0) return;
    if (!r) { out[0] = '\0'; return; }
    const std::string s = AsRast(r)->DescribeSignals();
    const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(s.size()), cap - 1);
    std::memcpy(out, s.data(), n);
    out[n] = '\0';
}
int32_t RndRastPendingSigVal(void* r, uint64_t addr, uint64_t* out_val) {
    uint64_t v = 0;
    const bool ok = r && AsRast(r)->PendingSignalValue(static_cast<VAddr>(addr), v);
    if (out_val) *out_val = v;
    return ok ? 1 : 0;
}
void RndRastNewGuestWork(void* r) { if (r) AsRast(r)->NewGuestWorkInOrder(); }
void RndRastPubReadySub(void* r) { if (r) AsRast(r)->PublishReadySubmissionInOrder(); }
void RndRastProcDeadImgs(void* r) { if (r) AsRast(r)->ProcessDeadImagesInOrder(); }
void RndRastProcDlImgs(void* r) { if (r) AsRast(r)->ProcessDownloadImages(); }
void RndRastNoteFrameEnd(void* r, uint64_t f) { if (r) AsRast(r)->NoteFrameEndTask(f); }
void RndRastRetireSub(void* r) { if (r) AsRast(r)->RetireSubmission(); }
uint64_t RndRastPostQueued(void* r) { return (r && AsRast(r)->PostQueued()) ? 1ull : 0ull; }
void RndRastFlushPost(void* r) { if (r) AsRast(r)->FlushPostThread(); }
void RndRastWaitPrevFrame(void* r) { if (r) AsRast(r)->WaitPreviousFrame(); }
void RndRastStreamSubBoundary(void* r) { if (r) (void)AsRast(r)->StreamSubmitAtBoundary(); }
void RndRastFlushSpans(void* r, uint32_t retire_at_sub) {
    if (r) AsRast(r)->FlushPendingGameVkSpans(retire_at_sub != 0);
}
int32_t RndRastHasSpans(void* r) { return (r && AsRast(r)->HasPendingGameVkSpans()) ? 1 : 0; }
void RndRastFillBuf(void* r, uint64_t a, uint32_t b, uint32_t v, int32_t g, int32_t wr) {
    if (r) AsRast(r)->FillBuffer(static_cast<VAddr>(a), b, v, g != 0, wr != 0);
}
void RndRastCopyBuf(void* r, uint64_t d, uint64_t s, uint32_t b, int32_t dg, int32_t sg) {
    if (r) AsRast(r)->CopyBuffer(static_cast<VAddr>(d), static_cast<VAddr>(s), b, dg != 0, sg != 0);
}
int32_t RndRastWriteTs(void* r, uint64_t a, int32_t is_64) {
    return (r && AsRast(r)->WriteTimestampOnGpu(static_cast<VAddr>(a), is_64 != 0)) ? 1 : 0;
}
int32_t RndRastWriteLabel(void* r, uint64_t a, uint64_t v, uint32_t b) {
    return (r && AsRast(r)->WriteLabelOnGpu(static_cast<VAddr>(a), v, b)) ? 1 : 0;
}
int32_t RndRastWriteData(void* r, uint64_t a, const void* d, uint64_t s) {
    return (r && AsRast(r)->WriteDataOnGpu(static_cast<VAddr>(a), d, static_cast<u32>(s))) ? 1 : 0;
}
void RndRastNoteCmdWrite(void* r, uint64_t a, const void* d, uint64_t s) {
    if (r) AsRast(r)->NoteCommandWrite(static_cast<VAddr>(a), d, s, false);
}
void RndRastNoteCmdWriteOrder(void* r, uint64_t a, const void* d, uint64_t s) {
    if (r) AsRast(r)->NoteCommandWriteInOrder(static_cast<VAddr>(a), d, s);
}
void RndRastNoteLateCmdWrite(void* r, uint64_t a, const void* d, uint64_t s) {
    if (r) AsRast(r)->NoteLateCommandWrite(static_cast<VAddr>(a), d, s);
}
void RndRastNotePendingRead(void* r, uint64_t a, uint64_t s) {
    if (r) AsRast(r)->NotePendingRead(static_cast<VAddr>(a), s);
}
void RndRastNotePendingGpuWrite(void* r, uint64_t a, uint64_t s) {
    if (r) AsRast(r)->NotePendingGpuWrite(static_cast<VAddr>(a), s);
}
void RndRastNoteConstRam(void* r, uint64_t, const void*, uint64_t) {
    if (r) AsRast(r)->NoteConstRamDump();
}
void RndRastNoteCopyMem(void* r, uint64_t a, uint64_t s) {
    if (r) AsRast(r)->NoteCopyIntoMemory(static_cast<VAddr>(a), s);
}
void RndRastNoteReadyCe(void* r, uint64_t a, uint64_t s) {
    if (r) AsRast(r)->NoteReadyCeDump(static_cast<VAddr>(a), s);
}
void RndRastNoteStreamWork(void* r, uint64_t) { if (r) AsRast(r)->NoteStreamWork(); }
void RndRastNoteStreamWrite(void* r, uint64_t a, uint64_t s) {
    if (r) AsRast(r)->NoteStreamWrite(static_cast<VAddr>(a), s);
}
int32_t RndRastDmaWriteCpu(void* r, uint64_t dst, uint32_t bytes) {
    return (r && AsRast(r)->DmaMayWriteOnCpu(static_cast<VAddr>(dst), bytes)) ? 1 : 0;
}
int32_t RndRastDmaCopyCpu(void* r, uint64_t dst, uint64_t src, uint32_t bytes) {
    return (r && AsRast(r)->DmaMayCopyOnCpu(static_cast<VAddr>(dst), static_cast<VAddr>(src), bytes))
               ? 1
               : 0;
}
void RndRastReadMem(void* r, void* dst, uint64_t src, uint64_t size) {
    if (r) (void)AsRast(r)->ReadMemory(static_cast<VAddr>(src), size, dst != nullptr);
}
void RndRastWaitHostCopies(void* r) { if (r) AsRast(r)->WaitHostCopies(); }
void RndRastWaitHostCopiesFor(void* r, uint64_t a, uint64_t s) {
    if (r) AsRast(r)->WaitHostCopiesFor(static_cast<VAddr>(a), s);
}
void RndRastWaitPendingReads(void* r, uint64_t a, uint64_t s) {
    if (r) AsRast(r)->WaitForPendingReads(static_cast<VAddr>(a), s);
}
void RndRastWaitInPlaceReads(void* r, uint64_t a, uint64_t s) {
    if (r) AsRast(r)->WaitForInPlaceReadsOf(static_cast<VAddr>(a), s);
}
void RndRastWaitReadyReads(void* r, uint64_t a, uint64_t s) {
    if (r) AsRast(r)->WaitForReadyReadsOf(static_cast<VAddr>(a), s);
}
void RndRastSetDirectCb(void* r, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    if (!r) return;
    if (a0 == 0 && a1 == 0) {
        AsRast(r)->SetDirectIbRange(a2, a3);
    } else {
        AsRast(r)->SetDirectCbRanges(a0, a1, a2, a3);
    }
}
uint64_t RndRastOccEvents(void* r) { return r ? AsRast(r)->OcclusionEvents() : 0ull; }
int32_t RndRastOccEvent(void* r, uint64_t addr, uint32_t pairs) {
    return (r && AsRast(r)->OcclusionEvent(static_cast<VAddr>(addr), pairs)) ? 1 : 0;
}
int32_t RndRastCanBatchOcc(void* r, const uint32_t*, uint32_t) {
    return (r && AsRast(r)->CanBatchOcclusionEvent()) ? 1 : 0;
}
int32_t RndRastOccTranslated() { return Vulkan::Rasterizer::OcclusionTranslated() ? 1 : 0; }
int32_t RndRastEnqOcc(void* r, uint64_t addr, uint32_t pairs) {
    return (r && AsRast(r)->EnqueuePendingGameVkOcclusion(static_cast<VAddr>(addr), pairs)) ? 1 : 0;
}
int32_t RndRastHostMarkers(void*) { return EmulatorSettings.IsVkHostMarkersEnabled() ? 1 : 0; }
uint64_t RndRastCurrentTick(void* r) { return r ? AsRast(r)->CurrentTick() : 0ull; }
int32_t RndRastSignalsPublished(void* r, uint64_t pos) {
    return (!r || AsRast(r)->SignalsPublished(pos)) ? 1 : 0;
}
void* RndDrawPrepBuild(void* r, const uint32_t* words, uint32_t dwords) {
    if (!r || !words || dwords == 0) return nullptr;
    auto& prep = AsRast(r)->GetDrawPreparation();
    if (!prep.Enabled()) return nullptr;
    auto sub = prep.Build(std::span<const u32>{words, dwords});
    if (!sub) return nullptr;
    return new std::shared_ptr<Vulkan::DrawPreparation::Submission>(std::move(sub));
}
void RndDrawPrepEnqueue(void* r, uint64_t seq, void* built) {
    if (!built) return;
    std::unique_ptr<std::shared_ptr<Vulkan::DrawPreparation::Submission>> holder(
        static_cast<std::shared_ptr<Vulkan::DrawPreparation::Submission>*>(built));
    if (r) {
        AsRast(r)->GetDrawPreparation().Enqueue(seq, std::move(*holder));
    }
}
void RndRastMarkerBegin(void* r, const char* s, int32_t fg) {
    if (r) AsRast(r)->ScopeMarkerBegin(s ? s : "", fg != 0);
}
void RndRastMarkerEnd(void* r, int32_t fg) {
    if (r) AsRast(r)->ScopeMarkerEnd(fg != 0);
}
void RndRastMarkerColor(void* r, const char* s, uint32_t c, int32_t fg) {
    if (r) AsRast(r)->ScopedMarkerInsertColor(s ? s : "", c, fg != 0);
}
int32_t RndDrawPrepEnabled(void* r) {
    return (r && AsRast(r)->GetDrawPreparation().Enabled()) ? 1 : 0;
}
void RndDrawPrepBegin(void* r, uint64_t seq, const uint32_t* regs, uint32_t count, uint64_t csum) {
    if (r && regs && count >= Gcn::Regs::NumRegs) {
        AsRast(r)->GetDrawPreparation().BeginSubmission(seq, *reinterpret_cast<const Gcn::Regs*>(regs),
                                                        csum);
    }
}
void* RndDrawPrepNext(void* r) {
    return r ? const_cast<Vulkan::PreparedDraw*>(AsRast(r)->GetDrawPreparation().NextDraw())
             : nullptr;
}
void RndDrawPrepEnd(void* r, uint64_t) {
    if (r) AsRast(r)->GetDrawPreparation().EndSubmission();
}
void RndLlStart() { Vulkan::LowLatency::Get().GameFrameStart(); }
void RndLlEnd() { Vulkan::LowLatency::Get().GameFrameEnd(); }
void RndFcAddDisplay(void*, uint64_t a) { Vulkan::FrameCapture::AddDisplayBuffer(static_cast<VAddr>(a)); }
void RndFcOnFlip(void*, uint64_t a) { Vulkan::FrameCapture::OnFlip(static_cast<VAddr>(a)); }
void RndSubmitSyncReport(const char* s) { Vulkan::SubmitSync::Report(s); }
void RndBreadcrumbsReport() { Vulkan::Breadcrumbs::ReportUnfinished("ps4"); }
int32_t RndGmHostImported() { return BbGuestMemory::HostImported() ? 1 : 0; }
int32_t RndGmLazy() { return BbGuestMemory::Lazy() ? 1 : 0; }
int32_t RndDrawPipeInPassWorker() { return Vulkan::DrawPipe::InPassWorker() ? 1 : 0; }

BineEnvOps g_env_ops{};
BineCoherenceOps g_coherence_ops{};
BineTelemetryOps g_telemetry_ops{};
BineSettingsOps g_settings_ops{};
BineReadyOps g_ready_ops{};
BineGameVkDirectOps g_game_vk_ops{};
BineRenderHostOps g_render_ops{};
BinePs4RuntimeOps g_ps4_runtime_ops{};
BineGpuHostApi g_gpu_host_api{};

int EnvOpsExperimentBit(void*, uint64_t bit) {
    return BbToggle::Experiment(bit) ? 1 : 0;
}

int EnvOpsVarKind(void*, const char* name) {
    return name != nullptr ? bbgpu_env_var_kind(name, std::strlen(name)) : BINE_ENV_VAR_UNKNOWN;
}

int CoreGetEnvBool(const char* name, int default_value) {
    return bb_env_cached_bool(name, default_value);
}

int64_t CoreGetEnvInt(const char* name, int64_t fallback) {
    return static_cast<int64_t>(bb_env_cached_int(name, static_cast<long long>(fallback)));
}

const char* CoreGetEnvStr(const char* name) {
    const char* v = bb_env_cached_get(name);
    return v != nullptr ? v : "";
}

int CoreExperimentBit(uint64_t bit) {
    return BbToggle::Experiment(bit) ? 1 : 0;
}

} // namespace

void RefreshGameVkEnvFlags() noexcept {
    std::atomic_ref<int32_t>{g_gvd_enabled_flag}.store(
        Vulkan::GameVkDirect::Enabled() ? 1 : 0, std::memory_order_release);
    std::atomic_ref<int32_t>{g_gvd_hook_direct_flag}.store(
        Vulkan::GameVkDirect::HookDirectEnabled() ? 1 : 0, std::memory_order_release);
}

void PopulateCoreApiTables(BineCoreApi& api) {
    bb_env_populate_bine_ops(&g_env_ops);
    g_env_ops.experiment_bit = EnvOpsExperimentBit;
    g_env_ops.env_var_kind = EnvOpsVarKind;
    bine_coherence_ops_init(&g_coherence_ops);
    g_coherence_ops.chunk_shift = BbMem::ChunkEpoch::Shift;
    g_coherence_ops.chunk_limit = BbMem::ChunkEpoch::Limit;
    g_coherence_ops.chunk_epoch_table =
        reinterpret_cast<const volatile uint32_t* const*>(&BbMem::ChunkEpoch::table);
    if (const BineGpuResourcesApi* res_api = bine_gpu_resources_get_api();
        bine_gpu_resources_api_usable(res_api) != 0 && res_api->chunk_epoch_get_shared != nullptr) {
        if (BineGpuChunkEpochSharedState* sh = res_api->chunk_epoch_get_shared()) {
            BbMem::BindSharedCpuChangeEpoch(
                reinterpret_cast<std::atomic<u64>*>(&sh->cpu_change_epoch));
        }
    }
    g_coherence_ops.cpu_change_epoch =
        reinterpret_cast<const volatile uint64_t*>(BbMem::CpuChangeEpochAtomicPtr());
    static int32_t g_chunk_mode = static_cast<int32_t>(BbMem::ChunkEpoch::GetMode());
    g_chunk_mode = static_cast<int32_t>(BbMem::ChunkEpoch::GetMode());
    g_coherence_ops.chunk_epoch_mode = &g_chunk_mode;
    g_coherence_ops.chunk_trapped = CohChunkTrapped;
    g_coherence_ops.chunk_bump = CohChunkBump;
    g_coherence_ops.chunk_init = CohChunkInit;
    g_coherence_ops.writer_census_enabled = CohWriterCensusEnabled;
    g_coherence_ops.writer_census_note_object = CohWriterCensusNoteObject;
    g_coherence_ops.writer_census_report = CohWriterCensusReport;
    g_coherence_ops.fault_sites_report = CohFaultSitesReport;
    g_coherence_ops.layer_lookup_in_place = CohLayerLookupInPlace;
    g_coherence_ops.layer_valid_version = CohLayerValidVersion;

    bine_telemetry_ops_init(&g_telemetry_ops);
    g_telemetry_ops.contributor_digest_a = BbContributors::kExpectedDigestA;
    g_telemetry_ops.contributor_digest_b = BbContributors::kExpectedDigestB;
    g_telemetry_ops.contributor_digest_c = BbContributors::kExpectedDigestC;
    g_telemetry_ops.contributor_digest_d = BbContributors::kExpectedDigestD;
    g_telemetry_ops.sections_enabled = TelSectionsEnabled;
    g_telemetry_ops.sections_cycles = reinterpret_cast<volatile uint64_t*>(BbSections::cycles.data());
    g_telemetry_ops.sections_count = BbSections::Count;
    g_telemetry_ops.sections_set_command_thread = TelSectionsSetCommandThread;
    g_telemetry_ops.sections_frame_end = TelSectionsFrameEnd;
    g_timeline_active_flag = BbTimeline::Get().path != nullptr ? 1 : 0;
    g_telemetry_ops.timeline_enabled = &g_timeline_active_flag;
    g_telemetry_ops.timeline_note = TelTimelineNote;
    g_telemetry_ops.threads_available = TelThreadsAvailable;
    g_telemetry_ops.threads_make_critical = TelThreadsMakeCritical;
    g_telemetry_ops.stats_add = TelStatsAdd;
    g_telemetry_ops.stats_store_u64 = TelStatsStoreU64;
    g_telemetry_ops.stats_load_u64 = TelStatsLoadU64;
    g_telemetry_ops.stats_store_i32 = TelStatsStoreI32;
    g_telemetry_ops.read_frame_stats = TelReadFrameStats;
    g_telemetry_ops.print_window_reports = TelPrintWindowReports;

    bine_settings_ops_init(&g_settings_ops);
    g_settings_ops.camera_speed_ptr = reinterpret_cast<const volatile float*>(&BbSettings::Get().camera_speed[0]);
    g_settings_ops.get_i32 = SetGetI32;
    g_settings_ops.set_i32 = SetSetI32;
    g_settings_ops.get_f32 = SetGetF32;
    g_settings_ops.set_f32 = SetSetF32;
    g_settings_ops.get_effect = SetGetEffect;
    g_settings_ops.set_effect = SetSetEffect;
    g_settings_ops.get_str = SetGetStr;
    g_settings_ops.save = SetSave;
    g_settings_ops.sync_aa = SetSyncAa;
    g_settings_ops.menu_text = SetMenuText;
    g_settings_ops.aspect_key = SetAspectKey;
    g_settings_ops.resolved_aspect = SetResolvedAspect;
    g_settings_ops.get_outputs = SetGetOutputs;
    g_settings_ops.nearest_output = SetNearestOutput;
    g_settings_ops.current_output = SetCurrentOutput;
    g_settings_ops.size_text = SetSizeText;
    g_settings_ops.preset_name = SetPresetName;
    g_settings_ops.upscaler_name = SetUpscalerName;
    g_settings_ops.frame_gen_name = SetFrameGenName;
    g_settings_ops.low_latency_name = SetLowLatencyName;
    g_settings_ops.effective_low_latency = SetEffectiveLowLatency;
    g_settings_ops.render_preset = SetRenderPreset;
    g_settings_ops.resolution_needs_restart = SetResolutionNeedsRestart;
    g_settings_ops.fixed_render_session = SetFixedRenderSession;
    g_settings_ops.hybrid_session = SetHybridSession;
    g_settings_ops.overlay_captures_input = SetOverlayCapturesInput;
    g_settings_ops.overlay_menu_open = SetOverlayMenuOpen;
    g_settings_ops.overlay_banner = SetOverlayBanner;
    g_settings_ops.effect_count = SetEffectCount;
    g_settings_ops.effect_info = SetEffectInfo;

    bine_ready_ops_init(&g_ready_ops);
    g_ready_ops.ready_wanted = RdyWanted;
    g_ready_ops.ready_images_wanted = RdyImagesWanted;
    g_ready_ops.ready_geom_tess_wanted = RdyGeomTessWanted;
    g_ready_ops.index_on_workers_wanted = RdyIndexOnWorkersWanted;
    g_ready_ops.non_ready_admit_wanted = RdyNonReadyAdmitWanted;
    g_ready_ops.context_unavailable = RdyContextUnavailable;
    g_ready_ops.has_table_flush_work = RdyHasTableFlushWork;
    g_ready_ops.scene_mip_bias_active = RdySceneMipBiasActive;
    g_ready_ops.has_pipeline_layout = RdyHasPipelineLayout;
    g_ready_ops.current_epoch = RdyCurrentEpoch;
    g_ready_ops.published_epoch = RdyPublishedEpoch;
    g_ready_ops.invalidation_epoch = RdyInvalidationEpoch;
    g_ready_ops.registration_seq = RdyRegistrationSeq;
    g_ready_ops.published_seq = RdyPublishedSeq;
    g_ready_ops.index_generation = RdyIndexGeneration;
    g_ready_ops.is_published_seq_covered = RdyIsPublishedSeqCovered;
    g_ready_ops.pre_register_image_slot = RdyPreRegImage;
    g_ready_ops.pre_register_sampler_slot = RdyPreRegSampler;
    g_ready_ops.lookup_image_index = RdyLookupImageIdx;
    g_ready_ops.lookup_sampler_index = RdyLookupSamplerIdx;
    g_ready_ops.match_ready_image_slot = RdyMatchImg;
    g_ready_ops.match_ready_sampler_slot = RdyMatchSmp;
    g_ready_ops.resolve_bind_table_binding = RdyResolveBindTable;
    g_ready_ops.stage_touches_ce = RdyStageTouchesCe;
    g_ready_ops.stage_roots_backed = RdyStageRootsBacked;
    g_ready_ops.note_ce_dump = RdyNoteCeDump;
    g_ready_ops.touches_ce_range = RdyTouchesCeRange;
    g_ready_ops.trace_image_key = RdyTraceImageKey;
    g_ready_ops.trace_sampler_key = RdyTraceSamplerKey;
    g_ready_ops.traps_enabled = RdyTrapsEnabled;
    g_ready_ops.traps_arm = RdyTrapsArm;
    g_ready_ops.traps_get_summary = RdyTrapsGetSummary;
    g_ready_ops.traps_report = RdyTrapsReport;
    g_ready_ops.census_enabled = RdyCensusEnabled;
    g_ready_ops.census_untrapped_entry = RdyCensusUntrappedEntry;
    g_ready_ops.census_note_untrapped = RdyCensusNoteUntrapped;
    g_ready_ops.census_note_no_candidate = RdyCensusNoteNoCandidate;
    g_ready_ops.census_note_no_stage_header = RdyCensusNoteNoStageHdr;
    g_ready_ops.census_report = RdyCensusReport;
    g_ready_ops.ce_ring_record_dump = RdyCeRingRecordDump;
    g_ready_ops.v2_module_version = RdyV2ModuleVersion;
    g_ready_ops.v2_translator_hash = RdyV2TranslatorHash;
    g_ready_ops.user_data_binding_for_stage = RdyUserDataBindingForStage;
    g_ready_ops.gpl_hash_color_spec = RdyGplHashColorSpec;
    g_ready_ops.gpl_is_supported = RdyGplIsSupported;
    g_ready_ops.gpl_create_pre_raster = RdyGplCreatePreRaster;
    g_ready_ops.gpl_create_fragment = RdyGplCreateFragment;
    g_ready_ops.spirv_cache_default_path = RdySpirvCacheDefaultPath;
    g_ready_ops.spirv_cache_is_header_valid = RdySpirvCacheIsValid;
    g_ready_ops.spirv_cache_load = RdySpirvCacheLoad;
    g_ready_ops.spirv_cache_save = RdySpirvCacheSave;
    g_ready_ops.ready_stage_state_hash = RdyStageStateHash;
    g_ready_ops.gpl_precompile_pipelines = RdyGplPrecompilePipelines;

    bine_game_vk_direct_ops_init(&g_game_vk_ops);
    RefreshGameVkEnvFlags();
    Game::RegisterEnvRefreshCallback(RefreshGameVkEnvFlags);
    Vulkan::GameVkDirect::RegisterHookDirectEnabledFlagPtr(&g_gvd_hook_direct_flag);
    g_game_vk_ops.enabled_ptr = &g_gvd_enabled_flag;
    g_game_vk_ops.hook_direct_enabled_ptr = &g_gvd_hook_direct_flag;
    g_game_vk_ops.enabled = GvdEnabled;
    g_game_vk_ops.verify_mode = GvdVerifyMode;
    g_game_vk_ops.report_enabled = GvdReportEnabled;
    g_game_vk_ops.on_demand_admit_enabled = GvdOnDemandAdmit;
    g_game_vk_ops.hook_direct_enabled = GvdHookDirectEnabled;
    g_game_vk_ops.hook_direct_on = GvdHookDirectOn;
    g_game_vk_ops.occlusion_batch_enabled = GvdOccBatchEnabled;
    g_game_vk_ops.shadow_skip_enabled = GvdShadowSkipEnabled;
    g_game_vk_ops.idle_flush_enabled = GvdIdleFlushEnabled;
    g_game_vk_ops.range_skip_enabled = GvdRangeSkipEnabled;
    g_game_vk_ops.on_submit_gfx = GvdOnSubmitGfx;
    g_game_vk_ops.try_take_span = GvdTryTakeSpan;
    g_game_vk_ops.try_take_submit_span = GvdTryTakeSubmitSpan;
    g_game_vk_ops.fast_packets_stop_off = GvdFastPacketsStopOff;
    g_game_vk_ops.release_span_list = GvdReleaseSpanList;
    g_game_vk_ops.profile_enabled = GvdProfileEnabled;
    g_game_vk_ops.note_prof_sample = GvdNoteProfSample;
    g_game_vk_ops.try_execute_span = GvdTryExecuteSpan;
    g_game_vk_ops.release_unused_span = GvdReleaseUnusedSpan;
    g_game_vk_ops.verify_arm = GvdVerifyArm;
    g_game_vk_ops.verify_check = GvdVerifyCheck;
    g_game_vk_ops.verify_armed = GvdVerifyArmed;
    g_game_vk_ops.observe_dcb_range = GvdObserveDcbRange;
    g_game_vk_ops.observe_dcb_draw = GvdObserveDcbDraw;
    g_game_vk_ops.observe_run_anchor = GvdObserveRunAnchor;
    g_game_vk_ops.close_addr_span = GvdCloseAddrSpan;
    g_game_vk_ops.close_dcb_span = GvdCloseDcbSpan;
    g_game_vk_ops.note_dcb_dwords_fast_packets = GvdNoteFastPackets;
    g_game_vk_ops.note_dcb_dwords_non_draw = GvdNoteNonDraw;
    g_game_vk_ops.note_dcb_dwords_skipped = GvdNoteSkipped;
    g_game_vk_ops.submit_coverage = GvdSubmitCoverage;
    g_game_vk_ops.note_shadow_submit = GvdNoteShadowSubmit;
    g_game_vk_ops.consume_recorded_draw_for_shadow = GvdConsumeRecordedDrawShadow;
    g_game_vk_ops.observe_imported_draw = GvdObserveImportedDraw;
    g_game_vk_ops.is_no_op_dma_data = GvdIsNoOpDmaData;
    g_game_vk_ops.is_non_occlusion_event_write = GvdIsNonOccEvent;
    g_game_vk_ops.observe_hook_set_reg = GvdHookSetReg;
    g_game_vk_ops.observe_hook_set_reg_pair = GvdHookSetRegPair;
    g_game_vk_ops.observe_hook_set_user_data = GvdHookSetUd;
    g_game_vk_ops.observe_hook_set_pointer_in_user_data = GvdHookSetPtrUd;
    g_game_vk_ops.observe_hook_set_vs_shader = GvdHookSetVs;
    g_game_vk_ops.observe_hook_set_ps_shader = GvdHookSetPs;
    g_game_vk_ops.observe_hook_set_es_shader = GvdHookSetEs;
    g_game_vk_ops.observe_hook_set_hs_shader = GvdHookSetHs;
    g_game_vk_ops.observe_hook_set_ls_shader = GvdHookSetLs;
    g_game_vk_ops.observe_hook_set_render_target = GvdHookSetRt;
    g_game_vk_ops.observe_hook_set_depth_render_target = GvdHookSetDrt;
    g_game_vk_ops.observe_hook_set_index_buffer = GvdHookSetIb;
    g_game_vk_ops.observe_hook_set_index_size = GvdHookSetIndexSize;
    g_game_vk_ops.observe_hook_set_blend_color = GvdHookSetBlendColor;
    g_game_vk_ops.observe_hook_set_viewport = GvdHookSetViewport;
    g_game_vk_ops.observe_hook_set_num_instances = GvdHookSetNumInst;
    g_game_vk_ops.observe_hook_set_predication = GvdHookSetPred;
    g_game_vk_ops.observe_hook_allocate = GvdHookAlloc;
    g_game_vk_ops.observe_hook_advance_raw = GvdHookAdvRaw;

    bine_render_host_ops_init(&g_render_ops);
    g_render_ops.presenter_create = RndPresenterCreate;
    g_render_ops.presenter_destroy = RndPresenterDestroy;
    g_render_ops.presenter_is_hdr_supported = RndPresenterHdrSupported;
    g_render_ops.presenter_set_hdr = RndPresenterSetHdr;
    g_render_ops.presenter_set_gamma = RndPresenterSetGamma;
    g_render_ops.presenter_register_vo_surface = RndPresenterRegVo;
    g_render_ops.presenter_prepare_blank_frame = RndPresenterPrepBlank;
    g_render_ops.presenter_prepare_frame = RndPresenterPrepFrame;
    g_render_ops.presenter_present = RndPresenterPresent;
    g_render_ops.presenter_wait_rendered = RndPresenterWaitRendered;
    g_render_ops.rasterizer_draw = RndRastDraw;
    g_render_ops.rasterizer_draw_indirect = RndRastDrawInd;
    g_render_ops.rasterizer_dispatch_direct = RndRastDisp;
    g_render_ops.rasterizer_dispatch_indirect = RndRastDispInd;
    g_render_ops.rasterizer_drain_draw_pipe = RndRastDrain;
    g_render_ops.rasterizer_run_in_order = RndRastRunInOrder;
    g_render_ops.rasterizer_signal_after_gpu = RndRastSignalAfterGpu;
    g_render_ops.rasterizer_flush = RndRastFlush;
    g_render_ops.rasterizer_finish = RndRastFinish;
    g_render_ops.rasterizer_on_submit = RndRastOnSubmit;
    g_render_ops.rasterizer_submit_for_signals = RndRastSubmitSignals;
    g_render_ops.rasterizer_request_signal_flush = RndRastReqSignalFlush;
    g_render_ops.rasterizer_pipe_signals = RndRastPipeSignals;
    g_render_ops.rasterizer_has_unsubmitted_signals = RndRastHasUnsubSignals;
    g_render_ops.rasterizer_draw_pipe_idle = RndRastDrawPipeIdle;
    g_render_ops.rasterizer_draw_pipe_head = RndRastDrawPipeHead;
    g_render_ops.rasterizer_draw_pipe_reached = RndRastDrawPipeReached;
    g_render_ops.rasterizer_describe_signals = RndRastDescSignals;
    g_render_ops.rasterizer_pending_signal_value = RndRastPendingSigVal;
    g_render_ops.rasterizer_new_guest_work_in_order = RndRastNewGuestWork;
    g_render_ops.rasterizer_publish_ready_submission_in_order = RndRastPubReadySub;
    g_render_ops.rasterizer_process_dead_images_in_order = RndRastProcDeadImgs;
    g_render_ops.rasterizer_process_download_images = RndRastProcDlImgs;
    g_render_ops.rasterizer_note_frame_end_task = RndRastNoteFrameEnd;
    g_render_ops.rasterizer_retire_submission = RndRastRetireSub;
    g_render_ops.rasterizer_post_queued = RndRastPostQueued;
    g_render_ops.rasterizer_flush_post_thread = RndRastFlushPost;
    g_render_ops.rasterizer_wait_previous_frame = RndRastWaitPrevFrame;
    g_render_ops.rasterizer_stream_submit_at_boundary = RndRastStreamSubBoundary;
    g_render_ops.rasterizer_flush_pending_game_vk_spans = RndRastFlushSpans;
    g_render_ops.rasterizer_has_pending_game_vk_spans = RndRastHasSpans;
    g_render_ops.rasterizer_fill_buffer = RndRastFillBuf;
    g_render_ops.rasterizer_copy_buffer = RndRastCopyBuf;
    g_render_ops.rasterizer_write_timestamp_on_gpu = RndRastWriteTs;
    g_render_ops.rasterizer_write_label_on_gpu = RndRastWriteLabel;
    g_render_ops.rasterizer_write_data_on_gpu = RndRastWriteData;
    g_render_ops.rasterizer_note_command_write = RndRastNoteCmdWrite;
    g_render_ops.rasterizer_note_command_write_in_order = RndRastNoteCmdWriteOrder;
    g_render_ops.rasterizer_note_late_command_write = RndRastNoteLateCmdWrite;
    g_render_ops.rasterizer_note_pending_read = RndRastNotePendingRead;
    g_render_ops.rasterizer_note_pending_gpu_write = RndRastNotePendingGpuWrite;
    g_render_ops.rasterizer_note_const_ram_dump = RndRastNoteConstRam;
    g_render_ops.rasterizer_note_copy_into_memory = RndRastNoteCopyMem;
    g_render_ops.rasterizer_note_ready_ce_dump = RndRastNoteReadyCe;
    g_render_ops.rasterizer_note_stream_work = RndRastNoteStreamWork;
    g_render_ops.rasterizer_note_stream_write = RndRastNoteStreamWrite;
    g_render_ops.rasterizer_dma_may_write_on_cpu = RndRastDmaWriteCpu;
    g_render_ops.rasterizer_dma_may_copy_on_cpu = RndRastDmaCopyCpu;
    g_render_ops.rasterizer_read_memory = RndRastReadMem;
    g_render_ops.rasterizer_wait_host_copies = RndRastWaitHostCopies;
    g_render_ops.rasterizer_wait_host_copies_for = RndRastWaitHostCopiesFor;
    g_render_ops.rasterizer_wait_for_pending_reads = RndRastWaitPendingReads;
    g_render_ops.rasterizer_wait_for_in_place_reads_of = RndRastWaitInPlaceReads;
    g_render_ops.rasterizer_wait_for_ready_reads_of = RndRastWaitReadyReads;
    g_render_ops.rasterizer_set_direct_cb_ranges = RndRastSetDirectCb;
    g_render_ops.rasterizer_occlusion_events = RndRastOccEvents;
    g_render_ops.rasterizer_occlusion_event = RndRastOccEvent;
    g_render_ops.rasterizer_can_batch_occlusion_event = RndRastCanBatchOcc;
    g_render_ops.rasterizer_occlusion_translated = RndRastOccTranslated;
    g_render_ops.rasterizer_enqueue_pending_game_vk_occlusion = RndRastEnqOcc;
    g_render_ops.rasterizer_host_markers_enabled = RndRastHostMarkers;
    g_render_ops.rasterizer_scope_marker_begin = RndRastMarkerBegin;
    g_render_ops.rasterizer_scope_marker_end = RndRastMarkerEnd;
    g_render_ops.rasterizer_scoped_marker_insert_color = RndRastMarkerColor;
    g_render_ops.draw_prep_enabled = RndDrawPrepEnabled;
    g_render_ops.draw_prep_begin_submission = RndDrawPrepBegin;
    g_render_ops.draw_prep_next_draw = RndDrawPrepNext;
    g_render_ops.draw_prep_end_submission = RndDrawPrepEnd;
    g_render_ops.draw_prep_build = RndDrawPrepBuild;
    g_render_ops.draw_prep_enqueue = RndDrawPrepEnqueue;
    g_render_ops.rasterizer_current_tick = RndRastCurrentTick;
    g_render_ops.rasterizer_signals_published = RndRastSignalsPublished;
    g_render_ops.low_latency_game_frame_start = RndLlStart;
    g_render_ops.low_latency_game_frame_end = RndLlEnd;
    g_render_ops.frame_capture_add_display_buffer = RndFcAddDisplay;
    g_render_ops.frame_capture_on_flip = RndFcOnFlip;
    g_render_ops.submit_sync_report = RndSubmitSyncReport;
    g_render_ops.breadcrumbs_report_unfinished = RndBreadcrumbsReport;
    g_render_ops.guest_memory_host_imported = RndGmHostImported;
    g_render_ops.guest_memory_lazy = RndGmLazy;
    g_render_ops.draw_pipe_in_pass_worker = RndDrawPipeInPassWorker;

    bine_ps4_runtime_ops_init(&g_ps4_runtime_ops);
    g_ps4_runtime_ops.memory_note_write = +[](uint64_t a, uint64_t s) {
        if (runtime_memory_note_write) runtime_memory_note_write(static_cast<uintptr_t>(a), s);
    };
    g_ps4_runtime_ops.re_watch = +[](uint64_t a) {
        if (runtime_re_watch) runtime_re_watch(a);
    };
    g_ps4_runtime_ops.extra_direct_map = +[](uint64_t s, uint64_t al, void** out) -> int32_t {
        return runtime_extra_direct_map ? runtime_extra_direct_map(s, al, out) : -1;
    };
    g_ps4_runtime_ops.memory_set_grow = +[](const uint64_t* sa, uint64_t init) {
        if (runtime_memory_set_grow) runtime_memory_set_grow(sa, init);
    };
    g_ps4_runtime_ops.memory_deferred = +[](uint64_t* p, uint64_t* e) -> int32_t {
        return runtime_memory_deferred ? runtime_memory_deferred(p, e) : 0;
    };
    g_ps4_runtime_ops.memory_commit = +[](uint64_t p, uint64_t s) -> int32_t {
        return runtime_memory_commit ? runtime_memory_commit(p, s) : -1;
    };
    g_ps4_runtime_ops.memory_decommit = +[](uint64_t p, uint64_t s) -> int32_t {
        return runtime_memory_decommit ? runtime_memory_decommit(p, s) : -1;
    };
    g_ps4_runtime_ops.memory_commit_ahead = +[](uint64_t p, uint64_t s) {
        if (runtime_memory_commit_ahead) runtime_memory_commit_ahead(p, s);
    };
    g_ps4_runtime_ops.memory_resolve = +[](const char* n) -> uint64_t {
        return runtime_memory_resolve ? static_cast<uint64_t>(runtime_memory_resolve(n)) : 0ull;
    };
    g_ps4_runtime_ops.file_translate = +[](const char* g, char* o, size_t s) -> int32_t {
        return runtime_file_translate ? runtime_file_translate(g, o, s) : -1;
    };
    g_ps4_runtime_ops.file_user_dir = +[]() -> const char* {
        return runtime_file_user_dir ? runtime_file_user_dir() : "";
    };
    g_ps4_runtime_ops.savedata_active_slot = +[](char* d, size_t s) -> int32_t {
        return runtime_savedata_active_slot ? runtime_savedata_active_slot(d, s) : -1;
    };

    if (api.env_ops == nullptr) {
        api.env_ops = &g_env_ops;
    }
    if (api.get_env_bool == nullptr) {
        api.get_env_bool = CoreGetEnvBool;
    }
    if (api.get_env_int == nullptr) {
        api.get_env_int = CoreGetEnvInt;
    }
    if (api.get_env_str == nullptr) {
        api.get_env_str = CoreGetEnvStr;
    }
    if (api.experiment_bit == nullptr) {
        api.experiment_bit = CoreExperimentBit;
    }
    api.coherence_ops = &g_coherence_ops;
    api.telemetry_ops = &g_telemetry_ops;
    api.settings_ops = &g_settings_ops;
    api.ready_ops = &g_ready_ops;
    api.game_vk_ops = &g_game_vk_ops;
    api.render_ops = &g_render_ops;
    api.gpu_host = GetMonolithicGpuHostApi();
    api.register_frontend_hooks = BineHost::RegisterFrontendUiHooks;
    api.ps4_runtime_ops = &g_ps4_runtime_ops;
}

const BineGpuHostApi* GetMonolithicGpuHostApi() {
    if (g_gpu_host_api.struct_size == 0) {
        bine_gpu_host_api_init(&g_gpu_host_api);
        g_gpu_host_api.init = reinterpret_cast<BineGpuInitFn>(bbgpu_init);
        g_gpu_host_api.register_kernel = bbgpu_register_kernel;
        g_gpu_host_api.resolve = bbgpu_resolve;
        g_gpu_host_api.handle_fault = bbgpu_handle_fault;
        g_gpu_host_api.handle_illegal_instruction = bbgpu_handle_illegal_instruction;
        g_gpu_host_api.symbol_count = bbgpu_symbol_count;
        g_gpu_host_api.gnm_imports = bbgpu_gnm_imports;
        g_gpu_host_api.patch_image = bbgpu_patch_image;
        g_gpu_host_api.patch_image_ranges = reinterpret_cast<BineGpuPatchImgRangesFn>(bbgpu_patch_image_ranges);
        g_gpu_host_api.patch_sse4a = bbgpu_patch_sse4a;
        g_gpu_host_api.sse4a_report = bbgpu_sse4a_report;
        g_gpu_host_api.patch_f16c = bbgpu_patch_f16c;
        g_gpu_host_api.f16c_report = bbgpu_f16c_report;
        g_gpu_host_api.overlay_captures_input = bbgpu_overlay_captures_input;
        g_gpu_host_api.mouse_take = bbgpu_mouse_take;
        g_gpu_host_api.mouse_captured = bbgpu_mouse_captured;
        g_gpu_host_api.mouse_capture = bbgpu_mouse_capture;
        g_gpu_host_api.frame_aspect = bbgpu_frame_aspect;
        g_gpu_host_api.camera_state = bbgpu_camera_state;
        g_gpu_host_api.free_camera = bbgpu_free_camera;
        g_gpu_host_api.camera_look = bbgpu_camera_look;
        g_gpu_host_api.mouse_look_enable = bbgpu_mouse_look_enable;
        g_gpu_host_api.pointer_wanted = bbgpu_pointer_wanted;
        g_gpu_host_api.world_active = bbgpu_world_active;
        g_gpu_host_api.world_us = +[]() -> uint64_t { return bbgpu_world_us(); };
        g_gpu_host_api.video_active = bbgpu_video_active;
        g_gpu_host_api.video_skip = bbgpu_video_skip;
        g_gpu_host_api.filter_pad = bbgpu_filter_pad;
        g_gpu_host_api.text_input_begin = bbgpu_text_input_begin;
        g_gpu_host_api.text_input_poll = bbgpu_text_input_poll;
        g_gpu_host_api.trophy_setup = bbgpu_trophy_setup;
        g_gpu_host_api.trophy_unlock = bbgpu_trophy_unlock;
        g_gpu_host_api.overlay_banner = bbgpu_overlay_banner;
        g_gpu_host_api.add_event_filter = reinterpret_cast<BineGpuAddEventFilterFn>(bbgpu_add_event_filter);
        g_gpu_host_api.add_pad_filter = reinterpret_cast<BineGpuAddPadFilterFn>(bbgpu_add_pad_filter);
        g_gpu_host_api.add_pointer_query = bbgpu_add_pointer_query;
        g_gpu_host_api.apply_ready_preset = bbgpu_apply_ready_preset;
        g_gpu_host_api.env_var_kind = bbgpu_env_var_kind;
        g_gpu_host_api.dump_guest_writes = bbgpu_dump_guest_writes;
        g_gpu_host_api.coherence_census = &bbgpu_coherence_census;
        g_gpu_host_api.writer_census = &bbgpu_writer_census;
        g_gpu_host_api.coherence_note_write = bbgpu_coherence_note_write;
        g_gpu_host_api.writer_note_write = bbgpu_writer_note_write;
        g_gpu_host_api.export_shader_recipes = bbgpu_export_shader_recipes;
        g_gpu_host_api.filter_shader_recipes = bbgpu_filter_shader_recipes;
        g_gpu_host_api.import_shader_recipes = +[](const char* a, const char* b, const char* c,
                                                   uint64_t d, uint64_t e) -> int {
            return bbgpu_import_shader_recipes(a, b, c, d, e);
        };
        g_gpu_host_api.rebuild_shader_cache = bbgpu_rebuild_shader_cache;
        g_gpu_host_api.rebuild_shader_caches = bbgpu_rebuild_shader_caches;
        g_gpu_host_api.merge_shader_metas = bbgpu_merge_shader_metas;
        g_gpu_host_api.predict_shaders_test = bbgpu_predict_shaders_test;
        g_gpu_host_api.merge_shader_packs = bbgpu_merge_shader_packs;
        g_gpu_host_api.meta_reconstruct_test = bbgpu_meta_reconstruct_test;
        g_gpu_host_api.spec_census = bbgpu_spec_census;
        g_gpu_host_api.scan_shaders = bbgpu_scan_shaders;
        g_gpu_host_api.precompile = bbgpu_precompile;
        g_gpu_host_api.shader_stats = bbgpu_shader_stats;
    }
    return &g_gpu_host_api;
}

} // namespace BineHost

extern "C" BINE_API_EXPORT const BineGpuHostApi* BineGetGpuHostApi(void) {
    return BineHost::GetMonolithicGpuHostApi();
}
