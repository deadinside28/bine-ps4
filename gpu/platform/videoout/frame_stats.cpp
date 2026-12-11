// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: BB_FRAME_STATS=1: every 5 seconds, the flip rate, frame time spread and what the GPU
// side spent its time on; long frames (over 40 ms) get a line of their own. BB_FRAME_LOG=path:
// one CSV line per flip.

#include <algorithm>
#include "platform/ps4_common.h"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include <dirent.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include "bbport_heap_sites.h"
#include "platform/kernel/event_queue.h"
#include "platform/ps4_host_bridge.h"
#include "platform/videoout/frame_stats.h"

#ifdef _WIN32
extern "C" unsigned long long bb_win32_protect_calls(void); // posix_memory.cpp
#endif

namespace BbVideoOut {

bool FrameStatsEnabled() {
    static const bool enabled = bb_env_on("BB_FRAME_STATS");
    return enabled;
}

/// bbport: memory per statistics window: the kernel's count for the game (VRAM and GTT of its
/// DRM clients, RSS) and the parts we know of. GTT holds the game's direct memory (fixed).
static void PrintMemory(const BineFrameStatsSnapshot& snap) {
    u64 vram_kib = 0, gtt_kib = 0;
    std::vector<u64> clients;
    if (DIR* dir = opendir("/proc/self/fdinfo")) {
        while (const dirent* entry = readdir(dir)) {
            char path[64];
            std::snprintf(path, sizeof(path), "/proc/self/fdinfo/%s", entry->d_name);
            FILE* file = std::fopen(path, "r");
            if (!file) {
                continue;
            }
            char line[160];
            bool drm = false;
            unsigned long long client = 0, vram = 0, gtt = 0;
            while (std::fgets(line, sizeof(line), file)) {
                drm |= std::strncmp(line, "drm-driver:", 11) == 0;
                std::sscanf(line, "drm-client-id: %llu", &client);
                std::sscanf(line, "drm-memory-vram: %llu", &vram);
                std::sscanf(line, "drm-memory-gtt: %llu", &gtt);
            }
            std::fclose(file);
            // Duplicated descriptors share a client.
            if (drm && std::find(clients.begin(), clients.end(), client) == clients.end()) {
                clients.push_back(client);
                vram_kib += vram;
                gtt_kib += gtt;
            }
        }
        closedir(dir);
    }
    unsigned long long size_pages = 0, rss_pages = 0;
    if (FILE* statm = std::fopen("/proc/self/statm", "r")) {
        if (std::fscanf(statm, "%llu %llu", &size_pages, &rss_pages) != 2) {
            rss_pages = 0;
        }
        std::fclose(statm);
    }
    const u64 rss = u64(rss_pages) * u64(sysconf(_SC_PAGESIZE));
#ifndef _WIN32
    // The game's memory in the runtime's memfd: allocated pages (lazy guest memory leaves the
    // ones nobody touched out; the GPU's imports pin theirs).
    if (const int fd = BinePs4::Host::PoolFd(); fd >= 0) {
        u64 resident = 0;
        for (off_t at = 0;;) {
            const off_t data = lseek(fd, at, SEEK_DATA);
            if (data < 0) {
                break;
            }
            const off_t hole = lseek(fd, data, SEEK_HOLE);
            if (hole <= data) {
                break;
            }
            resident += u64(hole - data);
            at = hole;
        }
        std::printf("Memory: the game's memory %llu MiB allocated in its memfd\n",
                    (unsigned long long)(resident >> 20));
    }
#endif
    const u64 device = snap.device_alloc_bytes - snap.device_free_bytes;
    const u64 vma_blocks = snap.vma_blocks, vma_used = snap.vma_used;
    std::printf("Memory: VRAM %llu MiB, GTT %llu MiB, RSS %llu MiB; Vulkan memory %llu MiB "
                "allocated (VMA blocks %llu MiB, %llu MiB of them used); Vulkan images %llu MiB; "
                "cached images %llu MiB in %llu; guest blocks in VRAM %llu MiB allocated, "
                "%llu MiB of it unused (%llu MiB moved back idle, %llu MiB unmapped, %llu MiB freed; %llu chunks, %llu emptied, blocks kept: %llu GPU-written, %llu not direct memory); texture collector: usage %llu MiB, starts at %llu MiB, %llu images freed, %llu GPU-written kept\n",
                (unsigned long long)(vram_kib >> 10), (unsigned long long)(gtt_kib >> 10),
                (unsigned long long)(rss >> 20), (unsigned long long)(device >> 20),
                (unsigned long long)(vma_blocks >> 20), (unsigned long long)(vma_used >> 20),
                (unsigned long long)(snap.vk_image_bytes >> 20),
                (unsigned long long)(snap.live_image_bytes >> 20),
                (unsigned long long)snap.live_images,
                (unsigned long long)(snap.residency_alloc_bytes >> 20),
                (unsigned long long)(snap.residency_unused_bytes >> 20),
                (unsigned long long)(snap.vram_idle_bytes >> 20),
                (unsigned long long)(snap.vram_unmapped_bytes >> 20),
                (unsigned long long)(snap.vram_chunks_freed_bytes >> 20),
                (unsigned long long)snap.residency_chunk_count,
                (unsigned long long)snap.evacuations,
                (unsigned long long)snap.evac_kept_gpu,
                (unsigned long long)snap.evac_kept_other,
                (unsigned long long)(snap.gc_used_bytes >> 20),
                (unsigned long long)(snap.gc_trigger_bytes >> 20),
                (unsigned long long)snap.gc_freed_images,
                (unsigned long long)snap.gc_kept_images);
}

namespace {

using Clock = std::chrono::steady_clock;

/// The counters read at every flip: a long frame and the frame log print their change since the
/// last flip.
struct FlipCounters {
    u64 gpu_ns = 0; // the GPU thread's CPU time (Windows: wall time)
    u64 images = 0, image_bytes = 0, buffer_bytes = 0;
    u64 t[6] = {}; // ns in: resident, protect, image create, image refresh, staging, host copy waits
    u64 protect_calls = 0, protect_pages = 0, revoke_calls = 0, revoke_pages = 0;
    u64 minor_faults = 0, signal_faults = 0, process_faults = 0;
    u64 copy_ns = 0, copy_bytes = 0, copy_cpu = 0, copy_sys = 0, copy_faults = 0;
    u64 read_faults = 0, read_fault_ns = 0, write_fault_ns = 0;
    u64 draws = 0, dispatches = 0, submissions = 0;
    u64 sys_us = 0, user_us = 0, preempted = 0, waits = 0;
};

FlipCounters ReadFlipCounters(const BineFrameStatsSnapshot& snap) {
    FlipCounters c;
    c.protect_calls = snap.protect_calls;
    c.protect_pages = snap.protect_pages;
    c.revoke_calls = snap.protect_revoke_calls;
    c.revoke_pages = snap.protect_revoke_pages;
    c.minor_faults = snap.gpu_minor_faults;
    c.signal_faults = snap.gpu_signal_faults;
    c.copy_cpu = snap.t_copy_cpu;
    c.copy_sys = snap.copy_sys_us;
    c.copy_faults = snap.copy_minflt;
    c.read_faults = snap.read_faults;
    c.read_fault_ns = snap.t_read_faults;
    c.write_fault_ns = snap.t_write_faults;
    c.copy_ns = snap.t_copy;
    c.copy_bytes = snap.copy_bytes;
    if (rusage usage{}; getrusage(RUSAGE_SELF, &usage) == 0) {
        c.process_faults = usage.ru_minflt;
    }
    const u64 t[6] = {snap.t_resident, snap.t_protect,
                      snap.t_image_create, snap.t_refresh,
                      snap.t_staging, snap.t_host_wait};
    std::copy(std::begin(t), std::end(t), std::begin(c.t));
    c.draws = snap.draws;
    c.dispatches = snap.dispatches;
    c.submissions = snap.submissions;
    c.sys_us = snap.gpu_sys_us;
    c.user_us = snap.gpu_user_us;
    c.preempted = snap.gpu_invol_switches;
    c.waits = snap.gpu_vol_switches;
    if (const int clock = snap.gpu_thread_clock; clock != -1) {
        timespec ts{};
        clock_gettime(static_cast<clockid_t>(clock), &ts);
        c.gpu_ns = u64(ts.tv_sec) * 1000000000ull + u64(ts.tv_nsec);
    } else {
        // No thread CPU clock (Windows): wall time, so the long-frame breakdowns below still print
        // (their "GPU thread" time is then the frame's).
        c.gpu_ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                           Clock::now().time_since_epoch())
                           .count());
    }
    c.images = snap.images_registered;
    c.image_bytes = snap.image_upload_bytes;
    c.buffer_bytes = snap.buffer_upload_bytes;
    return c;
}

/// A long frame's Vulkan calls: image creation steps, VRAM, queue submissions, device memory.
/// Called at every flip (the counts since the last one).
void PrintVulkanStall(bool long_frame, const BineFrameStatsSnapshot& snap) {
    static u64 stall_va, stall_vf, stall_van, stall_vfn, stall_vs, stall_vsn;
    const u64 vs = snap.t_vk_submit, vsn = snap.n_vk_submit;
    if (long_frame && vs - stall_vs > 5000000) {
        static u64 ic, ia, ib;
        const u64 c = snap.t_img_create, a = snap.t_img_alloc, b = snap.t_img_bind;
        std::printf("       image steps: create %.1f ms, memory %.1f ms, bind %.1f ms\n", (c - ic) / 1e6, (a - ia) / 1e6, (b - ib) / 1e6);
        const u64 vu = snap.vma_budget_used, vb = snap.vma_budget_total;
        std::printf("       VRAM: %llu of %llu MiB budget\n", (unsigned long long)(vu >> 20), (unsigned long long)(vb >> 20));
        ic = c; ia = a; ib = b;
        const double submit_ms = double(vs - stall_vs) / 1e6;
        std::printf("       vkQueueSubmit: %.1f ms in %llu calls\n", submit_ms,
                    (unsigned long long)(vsn - stall_vsn));
    }
    stall_vs = vs;
    stall_vsn = vsn;
    const u64 va = snap.t_vk_alloc, vf = snap.t_vk_free,
              van = snap.n_vk_alloc, vfn = snap.n_vk_free;
    if (long_frame && (va - stall_va) + (vf - stall_vf) > 5000000) {
        std::printf("       device memory calls: %.1f ms in %llu allocations, %.1f ms in %llu frees\n",
                    (va - stall_va) / 1e6, (unsigned long long)(van - stall_van),
                    (vf - stall_vf) / 1e6, (unsigned long long)(vfn - stall_vfn));
    }
    stall_va = va;
    stall_vf = vf;
    stall_van = van;
    stall_vfn = vfn;
}

/// A long frame's layer memory work and the runtime's write traps. Called at every flip.
void PrintLayerStall(bool long_frame, const BineFrameStatsSnapshot& snap) {
    static std::array<u64, 12> last_layer{};
    static u64 last_mprotects = 0, last_entries = 0;
    std::array<u64, 12> layer_now{};
    for (size_t i = 0; i < layer_now.size(); ++i) {
        layer_now[i] = snap.t_layer[i];
    }
    const u64 mprotects = snap.layer_mprotects;
    const u64 entries = snap.layer_entries_written;
    if (long_frame && layer_now != last_layer) {
        const auto ms = [&](size_t i) { return (layer_now[i] - last_layer[i]) / 1e6; };
        std::printf("       layer memory ms: traps set/cleared %.1f (%llu mprotect), "
                    "to VRAM %.1f, back in place %.1f, trap hits %.1f, yield %.1f, "
                    "volatile %.1f, republish %.1f (%llu entries: staging %.1f, guest view %.1f, "
                    "mirrors %.1f, copy %.1f), paged uploads %.1f\n",
                    ms(0), static_cast<unsigned long long>(mprotects - last_mprotects), ms(1),
                    ms(2), ms(3), ms(4), ms(5), ms(6),
                    static_cast<unsigned long long>(entries - last_entries), ms(8), ms(9),
                    ms(10), ms(11), ms(7));
    }
    // The runtime's write traps (every caller: this thread's mirrors and images, the game's
    // threads' fault handlers): time waiting for its locks against time protecting, and how much.
    static std::array<uint64_t, 4> last_trap{};
    std::array<uint64_t, 4> trap_now{};
    BinePs4::Host::TrapStats(&trap_now[0], &trap_now[1], &trap_now[2], &trap_now[3]);
    if (long_frame && trap_now[2] != last_trap[2]) {
        std::printf("       write traps (all threads): %llu calls, lock wait %.1f ms, protecting %.1f ms, %.1f MiB changed\n",
                    static_cast<unsigned long long>(trap_now[2] - last_trap[2]),
                    (trap_now[0] - last_trap[0]) / 1e6, (trap_now[1] - last_trap[1]) / 1e6,
                    (trap_now[3] - last_trap[3]) / 1048576.0);
    }
    last_trap = trap_now;
#ifdef _WIN32
    // How many VirtualProtect calls the mprotects above became (regions of one allocation join).
    static unsigned long long last_win_protects = 0;
    const unsigned long long win_protects = bb_win32_protect_calls();
    if (long_frame && win_protects != last_win_protects) {
        std::printf("       Windows: %llu VirtualProtect calls\n", win_protects - last_win_protects);
    }
    last_win_protects = win_protects;
#endif
    last_layer = layer_now;
    last_mprotects = mprotects;
    last_entries = entries;
}

/// What happened during a long frame (over 40 ms), from the counters and the work tallies.
void PrintStall(double frame_ms, const FlipCounters& c, const FlipCounters& last,
                const BineFrameStatsSnapshot& snap) {
    const bool long_frame = frame_ms > 40.0 && last.gpu_ns != 0;
    if (long_frame) {
        std::printf("       fault handlers: %llu read faults %.1f ms, write faults %.1f ms\n",
                    static_cast<unsigned long long>(c.read_faults - last.read_faults),
                    (c.read_fault_ns - last.read_fault_ns) / 1e6,
                    (c.write_fault_ns - last.write_fault_ns) / 1e6);
    }
    PrintVulkanStall(long_frame, snap);
    if (long_frame) {
        std::printf("Stall: %.1f ms frame; GPU thread on CPU %.1f ms; %llu images registered, "
                    "%.1f MB image uploads, %.1f MB buffer uploads\n",
                    frame_ms, (c.gpu_ns - last.gpu_ns) / 1e6,
                    static_cast<unsigned long long>(c.images - last.images),
                    (c.image_bytes - last.image_bytes) / 1e6,
                    (c.buffer_bytes - last.buffer_bytes) / 1e6);
        std::printf("       %llu draws, %llu dispatches, %llu submissions; GPU thread user %.1f ms, "
                    "kernel %.1f ms, %llu preempted, %llu waits\n",
                    static_cast<unsigned long long>(c.draws - last.draws),
                    static_cast<unsigned long long>(c.dispatches - last.dispatches),
                    static_cast<unsigned long long>(c.submissions - last.submissions),
                    (c.user_us - last.user_us) / 1e3, (c.sys_us - last.sys_us) / 1e3,
                    static_cast<unsigned long long>(c.preempted - last.preempted),
                    static_cast<unsigned long long>(c.waits - last.waits));
        std::printf("       ms in: resident %.1f, protect %.1f, image create %.1f, "
                    "image refresh %.1f, staging %.1f, waiting for host copies %.1f\n",
                    (c.t[0] - last.t[0]) / 1e6, (c.t[1] - last.t[1]) / 1e6,
                    (c.t[2] - last.t[2]) / 1e6, (c.t[3] - last.t[3]) / 1e6,
                    (c.t[4] - last.t[4]) / 1e6, (c.t[5] - last.t[5]) / 1e6);
    }
    PrintLayerStall(long_frame, snap);
    if (long_frame) {
        std::printf("       GPU thread page faults %llu (process %llu), protection faults %llu; "
                    "protect calls %llu (%llu pages), of which write-revoking %llu (%llu pages)\n",
                    static_cast<unsigned long long>(c.minor_faults - last.minor_faults),
                    static_cast<unsigned long long>(c.process_faults - last.process_faults),
                    static_cast<unsigned long long>(c.signal_faults - last.signal_faults),
                    static_cast<unsigned long long>(c.protect_calls - last.protect_calls),
                    static_cast<unsigned long long>(c.protect_pages - last.protect_pages),
                    static_cast<unsigned long long>(c.revoke_calls - last.revoke_calls),
                    static_cast<unsigned long long>(c.revoke_pages - last.revoke_pages));
    }
    if (long_frame && c.copy_ns > last.copy_ns) {
        std::printf("       guest copies %.1f MB in %.1f thread-ms, %.1f ms on CPU (kernel %.1f ms, "
                    "%llu page faults in large copies) (%.2f GB/s per thread)\n",
                    (c.copy_bytes - last.copy_bytes) / 1e6, (c.copy_ns - last.copy_ns) / 1e6,
                    (c.copy_cpu - last.copy_cpu) / 1e6, (c.copy_sys - last.copy_sys) / 1e3,
                    static_cast<unsigned long long>(c.copy_faults - last.copy_faults),
                    double(c.copy_bytes - last.copy_bytes) / double(c.copy_ns - last.copy_ns));
    }
}

/// bbport: BB_FRAME_LOG=path (with BB_FRAME_STATS): one line per flip, to find what the long
/// frames (stutter) have in common.
void WriteFrameLog(Clock::time_point now, double frame_ms, const FlipCounters& c,
                   const FlipCounters& last, const BineFrameStatsSnapshot& snap) {
    static FILE* const frame_log = [] () -> FILE* {
        const char* path = bb_env("BB_FRAME_LOG");
        FILE* file = path && *path ? std::fopen(path, "w") : nullptr;
        if (file) {
            std::fprintf(file, "t_s,frame_ms,present_wait_ms,tick_wait_ms,stage_a_cpu_ms,"
                               "images,image_mb,buffer_mb,protect_ms,resident_ms,create_ms,"
                               "refresh_ms,write_fault_ms,read_faults,guest_copy_mb,draws,"
                               "dispatches,submissions,compiles,kernel_ms,alloc_mb,"
                               "free_mb,stage_a_ms,stage_b_ms,vk_alloc_ms,vk_alloc_n,vk_free_ms,"
                               "vk_free_n,vk_submits,present_call_ms\n");
        }
        return file;
    }();
    if (!frame_log) {
        return;
    }
    static const auto log_start = now;
    static u64 log_twf, log_tick, log_present, log_compiles, log_rf;
    static u64 log_alloc, log_free;
    static u64 log_stage_a, log_stage_b;
    static u64 log_va, log_vf, log_van, log_vfn, log_vk_submits, log_present_call;
    static const double stage_ms =
        1e3 / double(std::max<u64>(BinePs4::Host::TscFrequency(), 1));
    const u64 tick = snap.tick_wait_ns, present = snap.present_wait_ns;
    const u64 compiles_now = snap.bb_compiles;
    // tick_wait_ns and the compile count are reset every stats window.
    const auto delta = [](u64 now_value, u64& last_value) {
        const u64 d = now_value >= last_value ? now_value - last_value : now_value;
        last_value = now_value;
        return d;
    };
    std::fprintf(frame_log,
                 "%.4f,%.2f,%.2f,%.2f,%.2f,%llu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%llu,"
                 "%.2f,%llu,%llu,%llu,%llu,%.2f,%.1f,%.1f,%.2f,%.2f,%.2f,%llu,%.2f,%llu,%llu,%.2f\n",
                 std::chrono::duration<double>(now - log_start).count(), frame_ms,
                 delta(present, log_present) / 1e6, delta(tick, log_tick) / 1e6,
                 last.gpu_ns ? (c.gpu_ns - last.gpu_ns) / 1e6 : 0.0,
                 static_cast<unsigned long long>(c.images - last.images),
                 (c.image_bytes - last.image_bytes) / 1e6,
                 (c.buffer_bytes - last.buffer_bytes) / 1e6, (c.t[1] - last.t[1]) / 1e6,
                 (c.t[0] - last.t[0]) / 1e6, (c.t[2] - last.t[2]) / 1e6,
                 (c.t[3] - last.t[3]) / 1e6, delta(c.write_fault_ns, log_twf) / 1e6,
                 static_cast<unsigned long long>(delta(c.read_faults, log_rf)),
                 (c.copy_bytes - last.copy_bytes) / 1e6,
                 static_cast<unsigned long long>(c.draws - last.draws),
                 static_cast<unsigned long long>(c.dispatches - last.dispatches),
                 static_cast<unsigned long long>(c.submissions - last.submissions),
                 static_cast<unsigned long long>(delta(compiles_now, log_compiles)),
                 last.gpu_ns ? (c.sys_us - last.sys_us) / 1e3 : 0.0,
                 delta(snap.device_alloc_bytes, log_alloc) / 1e6,
                 delta(snap.device_free_bytes, log_free) / 1e6,
                 // BB_SECTIONS=1: the decoding (stage A) and recording (stage B) time of the
                 // frame's work, from the section timers (0 without them).
                 delta(snap.section_a_decode_cycles, log_stage_a) * stage_ms,
                 delta(snap.section_b_packet_cycles, log_stage_b) * stage_ms,
                 delta(snap.t_vk_alloc, log_va) / 1e6,
                 static_cast<unsigned long long>(delta(snap.n_vk_alloc, log_van)),
                 delta(snap.t_vk_free, log_vf) / 1e6,
                 static_cast<unsigned long long>(delta(snap.n_vk_free, log_vfn)),
                 static_cast<unsigned long long>(
                     delta(snap.n_vk_submit, log_vk_submits)),
                 delta(snap.present_call_ns, log_present_call) / 1e6);
    static u32 unflushed = 0;
    if (++unflushed >= 120) {
        std::fflush(frame_log);
        unflushed = 0;
    }
}

/// The window's first line: frame rate, compiles, the GPU thread's cost and what it waited for.
void PrintFrameLine(double window, u32 frames, double worst_ms,
                    const BineFrameStatsSnapshot& snap) {
    const u32 compiles = static_cast<u32>(snap.bb_compiles);
    const u64 compile_ns = snap.bb_compile_ns;
    const u64 direct = snap.direct_recordings;
    const u64 faults = snap.tracker_faults;
    // GPU command thread CPU time per draw: comparable between builds even when the scene
    // (and so the frame rate) differs a little.
    static u64 window_draws = 0, window_gpu_us = 0, window_v2_draws = 0,
               window_bindless_draws = 0, window_bindless_stable = 0, window_span_draws = 0;
    static std::array<u64, sizeof(snap.v2_bindless_refusals) /
                               sizeof(snap.v2_bindless_refusals[0])>
        window_refusals{};
    const u64 all_draws = snap.draws;
    const u64 all_v2_draws = snap.v2_draws;
    const u64 gpu_us = snap.gpu_user_us + snap.gpu_sys_us;
    const double us_per_draw = all_draws > window_draws
                                   ? double(gpu_us - window_gpu_us) / (all_draws - window_draws)
                                   : 0.0;
    // BB_DRAW_STAT_SPANS: a recorded span's draws never enter Rasterizer::Draw, so the classic
    // us/draw denominator only names the fallback draws. The span line prints the real total.
    static const bool span_stat = bb_env_on("BB_DRAW_STAT_SPANS");
    const u64 all_span_draws = snap.span_draws;
    const u64 span_window_draws = all_span_draws - window_span_draws;
    const u64 total_window_draws = (all_draws - window_draws) + span_window_draws;
    const double draws_per_frame = frames ? double(total_window_draws) / frames : 0.0;
    const double span_draws_per_frame = frames ? double(span_window_draws) / frames : 0.0;
    const double total_us_per_draw =
        total_window_draws != 0 ? double(gpu_us - window_gpu_us) / double(total_window_draws)
                                : 0.0;
    const double v2_draws_per_frame =
        frames ? double(all_v2_draws - window_v2_draws) / frames : 0.0;
    const u64 all_bindless_draws = snap.v2_bindless_draws;
    const u64 all_bindless_stable = snap.v2_bindless_stable_draws;
    const u64 relayouts = snap.v2_bindless_relayouts;
    const u64 pool_full = snap.v2_bindless_pool_full;
    const u64 window_draw_delta = all_draws - window_draws;
    const double v2_share =
        window_draw_delta ? 100.0 * double(all_v2_draws - window_v2_draws) / window_draw_delta : 0.0;
    const double bindless_share =
        window_draw_delta ? 100.0 * double(all_bindless_draws - window_bindless_draws) /
                                window_draw_delta
                          : 0.0;
    const double bindless_per_frame =
        frames ? double(all_bindless_draws - window_bindless_draws) / frames : 0.0;
    const u64 bindless_window = all_bindless_draws - window_bindless_draws;
    const double bindless_stable_share =
        bindless_window ? 100.0 * double(all_bindless_stable - window_bindless_stable) /
                              bindless_window
                        : 0.0;
    const u64 v2_window = all_v2_draws - window_v2_draws;
    std::array<u64, window_refusals.size()> refusal_delta{};
    u64 refusal_total = 0;
    for (size_t i = 0; i < window_refusals.size(); ++i) {
        const u64 all = snap.v2_bindless_refusals[i];
        refusal_delta[i] = all - window_refusals[i];
        window_refusals[i] = all;
        refusal_total += refusal_delta[i];
    }
    window_draws = all_draws;
    window_span_draws = all_span_draws;
    window_v2_draws = all_v2_draws;
    window_bindless_draws = all_bindless_draws;
    window_bindless_stable = all_bindless_stable;
    window_gpu_us = gpu_us;
    std::printf("Frame stats: %.1f FPS, worst frame %.1f ms (vblank %u Hz); "
                "%u pipeline compiles, %.1f ms; %llu recorder syncs; "
                "%.0f write faults/s, %lld hot pages; GPU thread %.2f us/draw, "
                "%.0f draws/frame (span %.0f) (%.0f v2, %.0f%%; %.0f bindless, %.0f%%, %.0f%% layout stable, "
                "%llu relayouts, %llu pool full), idle %.1f%%; blocked: recorder %.1f%%, host copies "
                "%.1f%% (%.0f/frame, %.0f/frame not needed), copy threads %.1f%%, GPU ticks %.1f%%, "
                "presenter frames %.1f%%, frames ahead %.1f%%, present calls %.1f%%; "
                "reduced-size draws %.0f/frame of %.0f in the scene\n",
                frames / window, worst_ms, BinePs4::GetVblankFrequency(), compiles,
                compile_ns / 1e6, static_cast<unsigned long long>(direct),
                faults / window, static_cast<long long>(snap.hot_pages),
                us_per_draw, draws_per_frame, span_draws_per_frame, v2_draws_per_frame, v2_share,
                bindless_per_frame, bindless_share, bindless_stable_share,
                static_cast<unsigned long long>(relayouts),
                static_cast<unsigned long long>(pool_full),
                snap.gpu_idle_ns / (window * 1e7),
                snap.sync_recording_ns / (window * 1e7),
                snap.host_copies_wait_ns / (window * 1e7),
                frames ? double(snap.host_copy_waits) / frames : 0.0,
                frames ? double(snap.host_copy_waits_skipped) / frames : 0.0,
                snap.copy_threads_wait_ns / (window * 1e7),
                snap.tick_wait_ns / (window * 1e7),
                snap.frame_pool_wait_ns / (window * 1e7),
                [&] {
                    static u64 last = 0;
                    const u64 total = snap.present_wait_ns;
                    const u64 d = total - last;
                    last = total;
                    return d / (window * 1e7);
                }(),
                snap.present_call_ns / (window * 1e7),
                frames ? double(snap.reduced_draws) / frames : 0.0,
                frames ? double(snap.scene_draws) / frames : 0.0);
    if (span_stat) {
        std::printf("Frame span stats: %.0f span draws/frame, %.2f us/draw over all draws "
                    "(%llu span draws in the window)\n",
                    frames ? double(span_window_draws) / frames : 0.0, total_us_per_draw,
                    static_cast<unsigned long long>(span_window_draws));
    }
    if (const u64 gpl_links = snap.gpl_fast_links;
        gpl_links != 0 || snap.gpl_lib_misses != 0 || snap.gpl_optimized_links != 0 ||
        snap.gpl_optimized_hits != 0) {
        const u64 link_ns = snap.gpl_fast_link_total_ns;
        const double avg_us = gpl_links ? (double(link_ns) / double(gpl_links)) / 1000.0 : 0.0;
        const double avg_lto_ms = snap.gpl_optimized_links
                                      ? (double(snap.gpl_optimized_link_total_ns) /
                                         double(snap.gpl_optimized_links)) /
                                            1e6
                                      : 0.0;
        std::printf("GPL stats: %llu opt hits, %llu fast links (avg %.1f us), %llu LTO links "
                    "(avg %.2f ms); PreRaster %llu hits / %llu misses, FS %llu hits / %llu misses "
                    "(total %llu hits / %llu misses)\n",
                    static_cast<unsigned long long>(snap.gpl_optimized_hits),
                    static_cast<unsigned long long>(gpl_links), avg_us,
                    static_cast<unsigned long long>(snap.gpl_optimized_links), avg_lto_ms,
                    static_cast<unsigned long long>(snap.gpl_pre_raster_hits),
                    static_cast<unsigned long long>(snap.gpl_pre_raster_misses),
                    static_cast<unsigned long long>(snap.gpl_fs_hits),
                    static_cast<unsigned long long>(snap.gpl_fs_misses),
                    static_cast<unsigned long long>(snap.gpl_lib_hits),
                    static_cast<unsigned long long>(snap.gpl_lib_misses));
    }
    // BB_V2_BINDLESS census: the v2 draws that did not reach set 1, by the pipeline's first
    // refusal reason. Counted in RecordDrawBindings, so a replacement draw is not counted.
    if (refusal_total != 0) {
        static constexpr std::array<const char*, 11> names{
            "none",   "fragment_not_v2", "off",        "unavailable",  "injection",
            "allow",  "no_images",       "storage_image", "image_limit", "sampler_limit",
            "other"};
        std::printf("Bindless misses: %.0f/frame (%.0f%% of v2 draws):",
                    frames ? double(refusal_total) / frames : 0.0,
                    v2_window ? 100.0 * double(refusal_total) / double(v2_window) : 0.0);
        for (size_t i = 1; i < names.size(); ++i) {
            if (refusal_delta[i] != 0) {
                std::printf(" %s %llu;", names[i],
                            static_cast<unsigned long long>(refusal_delta[i]));
            }
        }
        std::printf("\n");
    }
    // BB_V2_BINDLESS census, image level: a v2 draw whose fragment stage keeps a sampled image
    // on its set-0 descriptor, by the first class that does. A stage that is not bindless at
    // all contributes its images too; with BB_V2_BINDLESS=1 these are the stage's bindless
    // images that an array could not take. The denominator is the v2 draws.
    {
        static std::array<u64, 6> window_image_misses{};
        std::array<u64, 6> delta{};
        u64 total = 0;
        for (size_t i = 0; i < delta.size(); ++i) {
            const u64 all = snap.v2_bindless_image_misses[i];
            delta[i] = all - window_image_misses[i];
            window_image_misses[i] = all;
            total += delta[i];
        }
        if (total != 0) {
            static constexpr std::array<const char*, 6> names{"none", "storage", "cube", "dim",
                                                              "integer", "other"};
            std::printf("Bindless image misses: %.0f/frame (%.1f%% of v2 draws):",
                        frames ? double(total) / frames : 0.0,
                        v2_window ? 100.0 * double(total) / double(v2_window) : 0.0);
            for (size_t i = 1; i < names.size(); ++i) {
                if (delta[i] != 0) {
                    std::printf(" %s %llu;", names[i],
                                static_cast<unsigned long long>(delta[i]));
                }
            }
            std::printf("\n");
        }
    }
    if (bb_env_on("BB_BINDLESS_TICK_CHECK")) {
        // A slot retired at or below the GPU's tick is collectable at the next Acquire; the
        // second counter says the Port was still recording beyond it, so a command that names
        // the slot may be in flight and read the element after its reuse.
        const u64 img = snap.v2_bindless_stale_retire_img;
        const u64 smp = snap.v2_bindless_stale_retire_smp;
        const u64 live = snap.v2_bindless_stale_retire_live;
        if (img != 0 || smp != 0 || live != 0) {
            std::printf("Bindless tick check: %llu image / %llu sampler slots retired at or below "
                        "the GPU tick, %llu of them while recording was still ahead of the GPU\n",
                        static_cast<unsigned long long>(img),
                        static_cast<unsigned long long>(smp),
                        static_cast<unsigned long long>(live));
        }
    }
    if (snap.ready_wanted != 0) {
        static u64 last_ready = 0;
        const u64 ready = snap.v2_ready_draws;
        const u64 delta = ready - last_ready;
        std::printf("Ready draws: %.0f/frame, %.2f%% of draws (%llu)%s",
                    frames ? double(delta) / frames : 0.0,
                    window_draw_delta ? 100.0 * double(delta) / window_draw_delta : 0.0,
                    static_cast<unsigned long long>(delta),
                    snap.ready_images_wanted != 0 ? ", with images\n" : ", image-less\n");
        last_ready = ready;
        static u64 last_index_pushed = 0, last_index_fallback = 0, last_index_mismatch = 0;
        const u64 index_pushed = snap.v2_ready_index_pushed;
        const u64 index_fallback = snap.v2_ready_index_fallback;
        const u64 index_mismatch = snap.v2_ready_index_mismatch;
        if (index_pushed != last_index_pushed || index_fallback != last_index_fallback ||
            index_mismatch != last_index_mismatch) {
            std::printf("Ready T#/S# index: %llu pushed, %llu hash fallback, %llu mismatches\n",
                        static_cast<unsigned long long>(index_pushed - last_index_pushed),
                        static_cast<unsigned long long>(index_fallback - last_index_fallback),
                        static_cast<unsigned long long>(index_mismatch - last_index_mismatch));
            last_index_pushed = index_pushed;
            last_index_fallback = index_fallback;
            last_index_mismatch = index_mismatch;
        }
    }
    // BB_V2_TABLE: the draws recorded from a set-2 row and how many resolved every V# into it
    // (a draw with a missing V# still names its row; the shader reads zero for that buffer).
    if (const u64 table = snap.v2_table_draws) {
        static u64 last_table = 0, last_full = 0;
        const u64 full = snap.v2_table_full_draws;
        const u64 delta = table - last_table;
        if (delta != 0) {
            std::printf("Table draws: %.0f/frame, %.1f%% fully table-driven of %llu\n",
                        frames ? double(delta) / frames : 0.0,
                        delta ? 100.0 * double(full - last_full) / double(delta) : 0.0,
                        static_cast<unsigned long long>(delta));
        }
        last_table = table;
        last_full = full;
    }
    {
        const u64 batches = snap.multi_draw_batches;
        const u64 merged = snap.multi_draw_merged;
        const u64 dpipe = snap.dedup_pipe;
        const u64 dpush = snap.dedup_push;
        const u64 dset0 = snap.dedup_set0;
        const u64 dvi = snap.dedup_vi;
        const u64 dvb = snap.dedup_vb;
        const u64 dib = snap.dedup_ib;
        if (batches || merged || dpipe || dpush || dset0 || dvi || dvb || dib) {
            const double f = frames ? double(frames) : 1.0;
            std::printf("Coalescing/frame: multi-draw %.0f merged into %.0f batches; skipped "
                        "pipe %.0f, push %.0f, set0 %.0f, vi %.0f, vb %.0f, ib %.0f\n",
                        double(merged) / f, double(batches) / f, double(dpipe) / f,
                        double(dpush) / f, double(dset0) / f, double(dvi) / f,
                        double(dvb) / f, double(dib) / f);
        }
    }
}

/// The window's memory lines: CPU writes over watched pages, memory use, what the draws bound
/// and how GPU data moved.
void PrintMemoryTraffic(double window, u32 frames, const BineFrameStatsSnapshot& snap) {
    if (const u64 notes = snap.cpu_write_notes) {
        std::printf("Write notices: %.0f/s, %.2f MB/s (libc copies over pages the GPU side "
                    "watches)\n",
                    notes / window, snap.cpu_write_note_bytes / (window * 1e6));
    }
    if (const u64 fast = snap.fast_writer_faults) {
        std::printf("Write faults of the game's bookkeeping without a pipeline wait: %.0f/s\n",
                    fast / window);
    }
    PrintMemory(snap);
    if (const u64 draws_n = snap.geometry_draws) {
        const double f = 1e6 * double(std::max<u64>(frames, 1));
        const u64 v0 = snap.vertex_bytes[0], v1 = snap.vertex_bytes[1];
        const u64 i0 = snap.index_bytes[0], i1 = snap.index_bytes[1];
        std::printf("Geometry bound per frame (%llu indexed draws): vertex %.2f MB in VRAM, %.2f MB "
                    "in place (%.0f %%); index %.2f MB in VRAM, %.2f MB in place (%.0f %%)\n",
                    (unsigned long long)(draws_n / std::max<u64>(frames, 1)), v1 / f, v0 / f,
                    100.0 * double(v0) / double(std::max<u64>(v0 + v1, 1)), i1 / f, i0 / f,
                    100.0 * double(i0) / double(std::max<u64>(i0 + i1, 1)));
    }
    if (const u64 in_place = snap.bound_in_place_bytes) {
        std::printf("Buffer bindings: %.1f MB/frame in place (%.1f GPU-written), %.1f MB/frame "
                    "VRAM copies\n",
                    in_place / (frames * 1e6),
                    snap.bound_in_place_written_bytes / (frames * 1e6),
                    snap.bound_vram_bytes / (frames * 1e6));
    }
    const u64 updates = snap.gpu_data_updates;
    const u64 copied_back = snap.copied_back_blocks;
    const u64 readbacks = snap.readbacks;
    const u64 late = snap.late_vram_writes;
    if (updates + copied_back + readbacks + late != 0) {
        std::printf("GPU data in VRAM: %.1f command writes/s put into it, %.1f exact writes/s "
                    "(labels, CPU bytes beside GPU data), %.1f blocks/s copied back, "
                    "%.1f readbacks/s\n",
                    updates / window, late / window, copied_back / window,
                    readbacks / window);
    }
}

/// BB_CP_CENSUS: the compute queues' work per frame and per virtual queue. Counters are exchanged
/// here; the graphics stream's dispatches are the total minus the compute queues' (the rest of
/// the window's dispatch count).
void PrintComputeCensus(double window, u32 frames, const BineFrameStatsSnapshot& snap) {
    static const bool on = bb_env_on("BB_CP_CENSUS");
    if (!on) {
        return;
    }
    const double f = double(std::max<u32>(frames, 1));
    constexpr std::size_t kAscCensusQueues = sizeof(snap.asc_queue_submits) / sizeof(snap.asc_queue_submits[0]);
    std::array<u64, kAscCensusQueues> q_subs{}, q_disp{}, q_waits{}, q_blocks{}, q_sig{}, q_semw{},
        rel{};
    bool any = false;
    u64 submissions = 0;
    for (std::size_t i = 0; i < kAscCensusQueues; ++i) {
        q_subs[i] = snap.asc_queue_submits[i];
        submissions += q_subs[i];
        q_disp[i] = snap.asc_queue_dispatches[i];
        q_waits[i] = snap.asc_queue_waits[i];
        q_blocks[i] = snap.asc_queue_wait_blocks[i];
        q_sig[i] = snap.asc_queue_sem_signals[i];
        q_semw[i] = snap.asc_queue_sem_waits[i];
        rel[i] = snap.asc_queue_releases[i];
        any |= q_subs[i] || q_disp[i] || q_waits[i] || q_sig[i] || q_semw[i] || rel[i];
    }
    const u64 dispatches = snap.asc_dispatches;
    const u64 waits = snap.asc_waits;
    const u64 blocked = snap.asc_wait_blocks;
    const u64 signals = snap.asc_sem_signals;
    const u64 sem_waits = snap.asc_sem_waits;
    const u64 releases = snap.asc_releases;
    const u64 acquires = snap.asc_acquires;
    static u64 last_total = 0;
    const u64 total = snap.dispatches;
    const u64 other = total - last_total > dispatches ? total - last_total - dispatches : 0;
    last_total = total;
    std::printf("Compute census: %.1f submissions, %.1f dispatches, %.1f WAIT_REG_MEM (%.1f "
                "blocked), %.1f semaphore waits, %.1f signals, %.1f releases, %.1f acquires a "
                "frame; %.1f dispatches in the graphics stream (%.0f/s)\n",
                submissions / f, dispatches / f, waits / f, blocked / f, sem_waits / f,
                signals / f, releases / f, acquires / f, other / f, other / window);
    // Only the queues that carried work get a field (nothing otherwise).
    if (any) {
        std::printf("Compute census queues:");
        for (std::size_t i = 0; i < kAscCensusQueues; ++i) {
            if (!(q_subs[i] || q_disp[i] || q_waits[i] || q_sig[i] || q_semw[i] || rel[i])) {
                continue;
            }
            std::printf(" q%zu %.1f sub %.1f disp %.1f wait(%.1f block) %.1f semw %.1f sems %.1f "
                        "rel",
                        i, q_subs[i] / f, q_disp[i] / f, q_waits[i] / f, q_blocks[i] / f, q_semw[i] / f,
                        q_sig[i] / f, rel[i] / f);
        }
        std::printf("\n");
    }
}

/// The window's lines on the game's side: its waits, heaps, Gnm submissions and fences, sleeps
/// and the guest memory the GPU side hands out.
void PrintGuestSide(double window, u32 frames, const BineFrameStatsSnapshot& snap) {
    BbKernel::ReportEqueueWaits(frames);
    if (static int heap_reports = 0; ++heap_reports % 6 == 1) {
        BbHeapSites::Report();
    }
    BinePs4::Host::WaitReport(double(frames));
    for (std::size_t i = 0; i < 4; ++i) {
        if (const u64 a = snap.range_allocators[i]) {
            std::printf("%s %#llx: %llu live, %.1f MB", i ? ";" : "GPU range allocators:",
                        (unsigned long long)a, (unsigned long long)snap.range_live[i],
                        snap.range_bytes[i] / 1e6);
        }
    }
    if (snap.range_allocators[0]) {
        std::printf("\n");
    }
    PrintComputeCensus(window, frames, snap);
    std::printf("Gnm: %.1f sceGnmSubmitDone/frame, %.1f sceGnmAreSubmitsAllowed/frame, %.1f refused/frame; "
                "guest waited for the previous frame %.1fx %.2f ms/frame; %.1f compute queue submissions/frame\n",
                snap.submit_done_calls / double(frames),
                snap.submits_allowed_queries / double(frames),
                snap.submits_refused / double(frames),
                snap.gnm_frame_waits / double(frames),
                snap.gnm_frame_wait_ns / (1e6 * double(frames)),
                snap.asc_submits / double(frames));
    std::printf("EOP fences: %llu decoded, %llu labels written, %lld pending; %.1f labels/frame "
                "written by the GPU\n",
                (unsigned long long)snap.eop_decoded,
                (unsigned long long)snap.eop_written,
                (long long)(snap.eop_decoded - snap.eop_written),
                snap.gpu_labels / double(frames));
    const u64 early = snap.idle_flushes;
    const u64 draining = snap.drain_flushes;
    if (early || draining) {
        std::printf("Honest labels: %.1f submissions/frame sent early (GPU idle), %.1f as the "
                    "GPU reached the last one\n",
                    early / double(frames), draining / double(frames));
    }
    if (const u64 stream = snap.stream_submits) {
        std::printf("Stream submit: %.1f submissions/frame sent mid-decode (GPU idle)\n",
                    stream / double(frames));
    }
    if (const u64 idle = snap.game_vk_idle_flushes;
        idle != 0 || snap.game_vk_idle_checks != 0) {
        const u64 caps = snap.game_vk_idle_caps;
        const u64 checks = snap.game_vk_idle_checks;
        const u64 busy = snap.game_vk_idle_busy;
        std::printf("Game VK idle flush: %.1f submissions/frame sent mid-DCB (GPU idle) + %.1f at "
                    "the cap; %.1f checks/frame, %.1f%% found the GPU busy\n",
                    idle / double(frames), caps / double(frames), checks / double(frames),
                    checks != 0 ? 100.0 * double(busy) / double(checks) : 0.0);
    }
    uint64_t sleeps = 0, sleep_ns = 0;
    BinePs4::Host::SleepStats(&sleeps, &sleep_ns);
    if (sleeps != 0 && frames != 0) {
        std::printf("Guest sleeps per frame: %.1f, %.2f ms\n", sleeps / double(frames),
                    sleep_ns / (frames * 1e6));
    }
    if (const u64 copies = snap.shadow_copies) {
        std::printf("Shadow copies: %.0f/frame, %.1f MB/frame (in-place data the CPU writes, "
                    "copied into VRAM for reading)\n",
                    copies / double(frames), snap.shadow_bytes / (frames * 1e6));
    }
    if (const u64 copies = snap.write_shadow_copies) {
        std::printf("Write shadows: %.0f/frame, %.1f KB/frame, %.0f bindings/frame read them, %.0f "
                    "small in-place reads without one (in-place GPU writes copied into VRAM after "
                    "their dispatch)\n",
                    copies / double(frames), snap.write_shadow_bytes / (frames * 1e3),
                    snap.write_shadow_hits / double(frames),
                    snap.write_shadow_misses / double(frames));
    }
    if (const u64 allocs = snap.gpu_range_allocs) {
        std::printf("Guest GPU memory: %.0f ranges/s handed out, %.2f MB/s\n", allocs / window,
                    snap.gpu_range_alloc_bytes / (window * 1e6));
    }
}

/// Frame pacing: spread of the guest flip intervals (judder that the mean hides).
void PrintPacing(const std::vector<double>& intervals) {
    if (intervals.size() <= 2) {
        return;
    }
    std::vector<double> sorted = intervals;
    std::sort(sorted.begin(), sorted.end());
    const double median = sorted[sorted.size() / 2];
    double sum = 0, sq = 0;
    u32 spikes = 0;
    for (const double ms : intervals) {
        sum += ms;
        sq += ms * ms;
        spikes += ms > 1.5 * median;
    }
    const double mean = sum / intervals.size();
    std::printf("Frame pacing: median %.2f ms, stddev %.2f ms, p99 %.2f ms, "
                "%u frames over 1.5x median\n",
                median, std::sqrt(std::max(0.0, sq / intervals.size() - mean * mean)),
                sorted[std::min(sorted.size() - 1, sorted.size() * 99 / 100)], spikes);
}

} // namespace

void OnFlipStats() {
    static Clock::time_point window_start = Clock::now(), last_flip = window_start;
    static u32 frames;
    static double worst_ms;
    static std::vector<double> intervals;
    static FlipCounters last;
    const auto now = Clock::now();
    const double frame_ms = std::chrono::duration<double, std::milli>(now - last_flip).count();
    worst_ms = std::max(worst_ms, frame_ms);
    intervals.push_back(frame_ms);
    last_flip = now;

    BineFrameStatsSnapshot flip_snap{};
    BinePs4::Telemetry()->read_frame_stats(&flip_snap, 0);
    const FlipCounters counters = ReadFlipCounters(flip_snap);
    PrintStall(frame_ms, counters, last, flip_snap);
    WriteFrameLog(now, frame_ms, counters, last, flip_snap);
    last = counters;

    ++frames;
    const double window = std::chrono::duration<double>(now - window_start).count();
    if (window < 5.0) {
        return;
    }
    BineFrameStatsSnapshot window_snap{};
    BinePs4::Telemetry()->read_frame_stats(&window_snap, 1);
    PrintFrameLine(window, frames, worst_ms, window_snap);
    static const bool window_markers = bb_env_on("BB_FRAME_STATS_CPU_WINDOW");
    if (window_markers) {
        using Ns = std::chrono::nanoseconds;
        std::printf("Frame CPU window: %u frames %lld %lld ns\n", frames,
                    static_cast<long long>(std::chrono::duration_cast<Ns>(
                                               window_start.time_since_epoch()).count()),
                    static_cast<long long>(std::chrono::duration_cast<Ns>(
                                               now.time_since_epoch()).count()));
    }
    PrintMemoryTraffic(window, frames, window_snap);
    PrintGuestSide(window, frames, window_snap);
    // bbport: parallel Vulkan recording (vk_scheduler.h): command buffer segments.
    if (const u64 submits = window_snap.recorded_submissions) {
        const u64 segments = window_snap.recorded_segments;
        std::printf("Recording: %.1f submissions/frame, %.2f command buffers each\n",
                    frames ? double(submits) / frames : 0.0, double(segments) / submits);
    }
    BinePs4::Telemetry()->print_window_reports(window, frames,
                                               window_snap.ready_details_wanted ? 1 : 0);
    PrintPacing(intervals);
    intervals.clear();
    window_start = now;
    frames = 0;
    worst_ms = 0;
}

} // namespace BbVideoOut
