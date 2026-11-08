// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/inf_cam_log.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#include "common/path_util.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h" // BbStats

namespace Vulkan::InfCamLog {

namespace {

/// The game's camera constant buffer: 240 bytes, a column-major 4x4 matrix in words 0-15 and the
/// camera position in words 48-50. The fourth column (words 12-15) is [0, 0, ~10, 0] (infinite
/// reversed-Z; 10 is the clip z, not metres) and the matrix's w row (words 3, 7, 11) is the
/// camera's forward axis in the world. The other 240-byte buffers of the game (instances, ...)
/// do not have this shape.
constexpr u64 CameraConstantSize = 240;

bool LooksLikeCamera(const float* data) {
    // The matrix's fourth column: no translation in x/y, a clip z ahead of the camera, and no w.
    if (data[12] != 0.0f || data[13] != 0.0f || data[15] != 0.0f || !(data[14] > 0.0f) ||
        data[14] > 1.0e4f) {
        return false;
    }
    const float forward[3] = {data[3], data[7], data[11]};
    const float length = std::sqrt(forward[0] * forward[0] + forward[1] * forward[1] +
                                   forward[2] * forward[2]);
    if (!(length > 0.9f && length < 1.1f)) {
        return false;
    }
    for (u32 i : {48u, 49u, 50u}) {
        if (!std::isfinite(data[i]) || std::fabs(data[i]) > 1.0e7f) {
            return false;
        }
    }
    // The game's world is far from the origin; a camera-like buffer with a zero position is a
    // pass that copies the scene's matrix for another purpose.
    return std::fabs(data[48]) + std::fabs(data[49]) + std::fabs(data[50]) >= 1.0f;
}

struct State {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point next = start;
    u64 last_draws = 0;
    u64 last_frames = 0;
    bool reported = false;
};

/// One line per interval, on the recording thread that saw the first camera binding after it.
void LogCamera(const float* data, State& state) {
    static std::mutex mutex;
    static FILE* file = nullptr;
    static bool open_failed = false;
    std::scoped_lock lock{mutex};
    const auto now = std::chrono::steady_clock::now();
    if (now < state.next) {
        return;
    }
    if (!file && !open_failed) {
        const char* value = bb_env("BB_INF_CAM_LOG");
        std::string path = value && std::strcmp(value, "1") != 0
                               ? std::string{value}
                               : Common::FS::GetUserPathString(Common::FS::PathType::LogDir) +
                                     "/inf_cam.log";
        file = std::fopen(path.c_str(), "a");
        if (!file) {
            std::fprintf(stderr, "inf camera log: cannot open %s\n", path.c_str());
            open_failed = true;
            return;
        }
        std::fprintf(file, "# t_s frame draws draws_per_frame pos_x pos_y pos_z "
                           "fwd_x fwd_y fwd_z right_x right_y right_z\n");
    }
    if (!file) {
        return;
    }
    const u64 draws = BbStats::draws.load(std::memory_order_relaxed);
    const u64 frames = BbStats::gpu_frames.load(std::memory_order_relaxed);
    const u64 frame_delta = frames - state.last_frames;
    const double draws_per_frame = frame_delta ? double(draws - state.last_draws) / double(frame_delta)
                                               : 0.0;
    const double t = std::chrono::duration<double>(now - state.start).count();
    // The x row of the matrix is the camera's right axis: (m0, m4, m8), as the matrix is
    // column-major. The w row (m3, m7, m11) is its forward axis.
    const float* right = &data[0];
    std::fprintf(file,
                 "%.3f %llu %llu %.1f %.3f %.3f %.3f %.4f %.4f %.4f %.4f %.4f %.4f\n", t,
                 (unsigned long long)frames, (unsigned long long)draws, draws_per_frame,
                 data[48], data[49], data[50], data[3], data[7], data[11], right[0], right[4],
                 right[8]);
    std::fflush(file);
    state.last_draws = draws;
    state.last_frames = frames;
    state.next = now + std::chrono::milliseconds(500);
    if (!state.reported) {
        state.reported = true;
        std::printf("inFAMOUS camera log: BB_INF_CAM_LOG on\n");
    }
}

} // namespace

bool Enabled() {
    static const bool on = [] {
        const char* value = bb_env("BB_INF_CAM_LOG");
        return value && value[0] && std::strcmp(value, "0") != 0;
    }();
    return on;
}

void OnConstant(const void* data, u64 size) {
    if (size != CameraConstantSize || !data) {
        return;
    }
    static State state;
    const auto* words = static_cast<const float*>(data);
    if (LooksLikeCamera(words)) {
        LogCamera(words, state);
    }
}

} // namespace Vulkan::InfCamLog
