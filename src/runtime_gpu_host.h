// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: MPL-2.0
#ifndef BB_RUNTIME_GPU_HOST_H
#define BB_RUNTIME_GPU_HOST_H

#include "bine/frontend.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) && !defined(_WIN32)
__attribute__((weak)) const BineGpuHostApi *BineGetGpuHostApi(void);
__attribute__((weak)) extern const void *g_runtime_gpu_host_api;
#else
const BineGpuHostApi *BineGetGpuHostApi(void);
extern const void *g_runtime_gpu_host_api;
#endif

static inline void runtime_set_gpu_host_api(const BineGpuHostApi *api) {
#if defined(__GNUC__) && !defined(_WIN32)
    if (&g_runtime_gpu_host_api != NULL) {
        g_runtime_gpu_host_api = (const void *)api;
    }
#else
    g_runtime_gpu_host_api = (const void *)api;
#endif
}

enum {
    BINE_RUNTIME_COHERENCE_LIBC = 0,
    BINE_RUNTIME_COHERENCE_FILE = 1,
    BINE_RUNTIME_WRITE_LIBC = 0,
    BINE_RUNTIME_WRITE_FILE = 1
};

static inline const BineGpuHostApi *runtime_gpu_host(void) {
#if defined(__GNUC__) && !defined(_WIN32)
    if (&g_runtime_gpu_host_api != NULL && g_runtime_gpu_host_api != NULL) {
        return (const BineGpuHostApi *)g_runtime_gpu_host_api;
    }
    return BineGetGpuHostApi ? BineGetGpuHostApi() : NULL;
#else
    if (g_runtime_gpu_host_api) {
        return (const BineGpuHostApi *)g_runtime_gpu_host_api;
    }
    return BineGetGpuHostApi();
#endif
}

static inline int runtime_gpu_video_active(void) {
    const BineGpuHostApi *api = runtime_gpu_host();
    return (api && api->video_active) ? api->video_active() : 0;
}

static inline int runtime_gpu_video_skip(void) {
    const BineGpuHostApi *api = runtime_gpu_host();
    return (api && api->video_skip) ? api->video_skip() : 0;
}

static inline int runtime_gpu_pointer_wanted(void) {
    const BineGpuHostApi *api = runtime_gpu_host();
    return (api && api->pointer_wanted) ? api->pointer_wanted() : 0;
}

static inline int runtime_gpu_free_camera(void) {
    const BineGpuHostApi *api = runtime_gpu_host();
    return (api && api->free_camera) ? api->free_camera() : 0;
}

static inline int runtime_gpu_camera_look(float yaw, float pitch) {
    const BineGpuHostApi *api = runtime_gpu_host();
    return (api && api->camera_look) ? api->camera_look(yaw, pitch) : 0;
}

static inline uint64_t runtime_gpu_camera_state(void) {
    const BineGpuHostApi *api = runtime_gpu_host();
    return (api && api->camera_state) ? api->camera_state() : 0;
}

static inline void runtime_gpu_mouse_capture(void) {
    const BineGpuHostApi *api = runtime_gpu_host();
    if (api && api->mouse_capture) api->mouse_capture();
}

static inline void runtime_gpu_mouse_look_enable(int enabled) {
    const BineGpuHostApi *api = runtime_gpu_host();
    if (api && api->mouse_look_enable) api->mouse_look_enable(enabled);
}

static inline void runtime_gpu_mouse_take(double *dx, double *dy, int *wheel_up, int *wheel_down) {
    const BineGpuHostApi *api = runtime_gpu_host();
    if (api && api->mouse_take) {
        api->mouse_take(dx, dy, wheel_up, wheel_down);
    } else {
        if (dx) *dx = 0;
        if (dy) *dy = 0;
        if (wheel_up) *wheel_up = 0;
        if (wheel_down) *wheel_down = 0;
    }
}

static inline int runtime_gpu_mouse_captured(void) {
    const BineGpuHostApi *api = runtime_gpu_host();
    return (api && api->mouse_captured) ? api->mouse_captured() : 0;
}

static inline int runtime_gpu_overlay_captures_input(void) {
    const BineGpuHostApi *api = runtime_gpu_host();
    return (api && api->overlay_captures_input) ? api->overlay_captures_input() : 0;
}

static inline uint64_t runtime_gpu_world_us(void) {
    const BineGpuHostApi *api = runtime_gpu_host();
    return (api && api->world_us) ? api->world_us() : 0;
}

static inline void runtime_gpu_filter_pad(uint32_t *buttons, const uint8_t *sticks) {
    const BineGpuHostApi *api = runtime_gpu_host();
    if (api && api->filter_pad) api->filter_pad(buttons, sticks);
}

#ifdef __cplusplus
}
#endif

#endif /* BB_RUNTIME_GPU_HOST_H */
