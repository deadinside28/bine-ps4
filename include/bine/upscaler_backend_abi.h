/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine open upscaler backend ABI: the C contract between the `libbine_upscaler.so` frame
 * plugin and an external user/system upscaler backend (for example a user-owned wrapper around a
 * vendor upscaler). The bridge carries only handles, extents, jitter and flags; no model weights,
 * no proprietary DLL and no vendor extension are part of this repository.
 *
 * The plugin loads a backend from BINE_UPSCALER_BACKEND (profile key `upscaler_backend`) with
 * dlopen and resolves
 *
 *     const bine_upscaler_backend_v1_t* bine_upscaler_backend_get_v1(void);
 *
 * A backend whose struct_size/abi_version do not match, whose status is not READY, or whose
 * dispatch returns BINE_UPSCALER_RESULT_FALLBACK is bypassed and the plugin's own open temporal
 * upscaler runs instead. The ABI is append-only: an owner fills struct_size with its capacity and
 * never reads past the size the other side declared.
 *
 * Everything here is pure C99/C11 and C++20, depends only on <stddef.h>, <stdint.h> and
 * <vulkan/vulkan.h>, and is layout-stable on x86-64 and x86-32: every exported struct starts with
 * struct_size/abi_version, enum values live in uint32_t fields and the static asserts below pin
 * the sizes an x86-32 compiler must also produce.
 */
#ifndef BINE_UPSCALER_BACKEND_ABI_H
#define BINE_UPSCALER_BACKEND_ABI_H

#include <stddef.h>
#include <stdint.h>

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef BINE_PTR_FIELD
#if defined(__LP64__) || defined(_WIN64) || (defined(__x86_64__) && !defined(__ILP32__)) || \
    defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
#define BINE_PTR_FIELD(type, name) type name
#else
#define BINE_PTR_FIELD(type, name) \
    type name; \
    uint32_t name##_pad32_
#endif
#endif

#define BINE_UPSCALER_BACKEND_ABI_VERSION 1u
#define BINE_UPSCALER_BACKEND_ENTRY_POINT "bine_upscaler_backend_get_v1"

/* Readiness of a loaded backend. Only READY is ever called. */
typedef enum bine_upscaler_backend_status_t {
    BINE_UPSCALER_BACKEND_READY = 0,       /* dispatch() may run */
    BINE_UPSCALER_BACKEND_FALLBACK = 1,    /* loaded, but wants the plugin's built-in upscaler */
    BINE_UPSCALER_BACKEND_UNSUPPORTED = 2, /* the device/formats do not fit this backend */
    BINE_UPSCALER_BACKEND_ERROR = 3        /* a broken backend; the plugin logs and falls back */
} bine_upscaler_backend_status_t;

/* Result of one dispatch. FALLBACK means "no commands were recorded, use the built-in path". */
typedef enum bine_upscaler_result_t {
    BINE_UPSCALER_RESULT_EXECUTED = 0,
    BINE_UPSCALER_RESULT_FALLBACK = 1,
    BINE_UPSCALER_RESULT_ERROR = 2
} bine_upscaler_result_t;

/* bine_upscaler_image_t::flags */
enum {
    BINE_UPSCALER_IMAGE_READ = 1u << 0,
    BINE_UPSCALER_IMAGE_WRITE = 1u << 1,
    BINE_UPSCALER_IMAGE_DEPTH = 1u << 2,
    BINE_UPSCALER_IMAGE_HISTORY = 1u << 3
};

/* bine_upscaler_dispatch_t::flags */
typedef uint32_t bine_upscaler_flags_t;
enum {
    BINE_UPSCALER_FLAG_NONE = 0u,
    BINE_UPSCALER_FLAG_REVERSED_Z = 1u << 0,
    BINE_UPSCALER_FLAG_HDR = 1u << 1,
    BINE_UPSCALER_FLAG_JITTER_IN_NDC = 1u << 2,
    BINE_UPSCALER_FLAG_MV_IS_PIXEL_SPACE = 1u << 3,
    BINE_UPSCALER_FLAG_CAMERA_CUT = 1u << 4,
    /* Pass metadata hints: skinning-driven characters and cel-shading / outline passes may move
     * or switch shading at a pixel without a trustworthy motion vector. */
    BINE_UPSCALER_FLAG_SKINNING_HINT = 1u << 5,
    BINE_UPSCALER_FLAG_CEL_SHADING_HINT = 1u << 6,
    BINE_UPSCALER_FLAG_DUPLICATE_FRAME = 1u << 7
};

/* One image of a dispatch. The plugin transitions colour/depth inputs to GENERAL before calling
 * and restores the layout recorded in the frame contract afterwards; a backend must not change
 * the layout itself. `layout` is the layout the image is in when dispatch() is called. */
typedef struct bine_upscaler_image_t {
    uint32_t struct_size;
    uint32_t abi_version;
    VkImage image;
    VkImageView view;
    VkFormat format;
    uint32_t width;
    uint32_t height;
    VkImageLayout layout;
    uint32_t flags; /* BINE_UPSCALER_IMAGE_* */
    uint32_t reserved;
} bine_upscaler_image_t;

/* bine_upscaler_dispatch_t::backend_flags */
enum {
    BINE_UPSCALER_BACKEND_FLAG_NONE = 0u,
    BINE_UPSCALER_BACKEND_FLAG_ENABLE_SHARPENING = 1u << 0,
    BINE_UPSCALER_BACKEND_FLAG_AUTO_EXPOSURE = 1u << 1,
    BINE_UPSCALER_BACKEND_FLAG_DEPTH_INFINITE = 1u << 2
};

/* Everything one upscale call carries. Assets are passed by the host at init (the same directory
 * the `fsr4_assets_dir`/BINE_FSR4_ASSETS_DIR profile key names); the dispatch repeats the string
 * so a backend that reloads assets per frame does not have to keep it. */
typedef struct bine_upscaler_dispatch_t {
    uint32_t struct_size;
    uint32_t abi_version;
    VkCommandBuffer command_buffer;
    bine_upscaler_image_t color;    /* low-res colour, sampled */
    bine_upscaler_image_t depth;    /* low-res depth, sampled; may be MISSING/zero */
    bine_upscaler_image_t motion;   /* optional pixel/UV motion vectors, sampled */
    bine_upscaler_image_t reactive; /* optional R8 reactive mask, sampled */
    bine_upscaler_image_t output;   /* display-size output, storage/colour attachment */
    uint32_t render_width;
    uint32_t render_height;
    uint32_t display_width;
    uint32_t display_height;
    float jitter_px[2];      /* current sub-pixel offset, render pixels unless JITTER_IN_NDC */
    float prev_jitter_px[2]; /* previous frame offset */
    /* Motion sign: motion = current - previous (the vector points from the previous position to
     * the current one), so a backend reprojects with previous = current - motion * mv_scale
     * (render pixels with MV_IS_PIXEL_SPACE, otherwise UV * render extent). Synthesized camera
     * motion is already in render pixels and is passed with mv_scale = {1, 1}. */
    float mv_scale[2];
    uint32_t flags; /* bine_upscaler_flags_t */
    uint32_t reset; /* non-zero: drop history (first frame, camera cut, resize) */
    const char *assets_dir; /* may be NULL/empty */
    uint32_t frame_index;   /* low 32 bits for v1 backends */
    uint32_t reserved;
    /* Append-only: display region (output pixels) the game's composite covers. All zero means the
     * whole output image. A backend that only knows the older prefix ignores this tail, so the
     * plugin does not call an external backend at all when the region is partial; the built-in
     * temporal upscaler handles it. See upscaler_plugin.cpp. */
    uint32_t output_x;
    uint32_t output_y;
    uint32_t output_width;
    uint32_t output_height;
    /* Append-only: full 64-bit frame index (use bine_upscaler_dispatch_frame_index()). */
    uint64_t frame_index_u64;
    /* Append-only: frame timing, exposure, RCAS sharpness and camera projection metadata. */
    float frame_time_ms;    /* <= 0 means unknown */
    float pre_exposure;     /* <= 0 means 1.0 */
    float sharpness;        /* [0, 1] RCAS sharpness; < 0 means disabled/default */
    float camera_near;      /* <= 0 means unknown */
    float camera_far;       /* <= 0 means unknown */
    float camera_fov_v_rad; /* <= 0 means unknown */
    uint32_t backend_flags; /* BINE_UPSCALER_BACKEND_FLAG_* */
    uint32_t reserved2;
    /* Append-only: optional game exposure and transparency/composition mask. */
    bine_upscaler_image_t exposure;
    bine_upscaler_image_t transparency_compose;
} bine_upscaler_dispatch_t;

typedef void (*bine_upscaler_log_fn_t)(void *user_data, int level, const char *message);

/* Device entry points handed to a backend once, resolved below the bine layer. */
typedef struct bine_upscaler_host_v1_t {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(VkInstance, instance);
    BINE_PTR_FIELD(VkPhysicalDevice, physical_device);
    BINE_PTR_FIELD(VkDevice, device);
    BINE_PTR_FIELD(VkQueue, queue);
    uint32_t queue_family_index;
    uint32_t reserved;
    BINE_PTR_FIELD(PFN_vkGetInstanceProcAddr, get_instance_proc_addr);
    BINE_PTR_FIELD(PFN_vkGetDeviceProcAddr, get_device_proc_addr);
    BINE_PTR_FIELD(bine_upscaler_log_fn_t, log_fn);
    BINE_PTR_FIELD(void *, user_data);
} bine_upscaler_host_v1_t;

typedef VkResult (*bine_upscaler_init_fn_t)(const bine_upscaler_host_v1_t *host,
                                            const char *assets_dir, void **user_ctx);
typedef void (*bine_upscaler_shutdown_fn_t)(void *user_ctx);
typedef bine_upscaler_result_t (*bine_upscaler_dispatch_fn_t)(
    void *user_ctx, const bine_upscaler_dispatch_t *dispatch);

/* The exported backend interface (one instance per process, like the frame plugin). */
typedef struct bine_upscaler_backend_v1_t {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const char *, name);
    uint32_t backend_version;
    uint32_t status; /* bine_upscaler_backend_status_t, set before init() is called */
    BINE_PTR_FIELD(bine_upscaler_init_fn_t, init);
    BINE_PTR_FIELD(bine_upscaler_shutdown_fn_t, shutdown);
    BINE_PTR_FIELD(bine_upscaler_dispatch_fn_t, dispatch);
} bine_upscaler_backend_v1_t;

typedef const bine_upscaler_backend_v1_t *(*bine_upscaler_backend_get_v1_fn_t)(void);

/* --- layout stability ---------------------------------------------------- */
#if defined(__cplusplus)
#define BINE_UPSCALER_STATIC_ASSERT(condition, message) static_assert(condition, message)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define BINE_UPSCALER_STATIC_ASSERT(condition, message) _Static_assert(condition, message)
#else
#define BINE_UPSCALER_SA_CAT_(a, b) a##b
#define BINE_UPSCALER_SA_CAT(a, b) BINE_UPSCALER_SA_CAT_(a, b)
#define BINE_UPSCALER_STATIC_ASSERT(condition, message) \
    typedef char BINE_UPSCALER_SA_CAT(bine_upscaler_sa_, __LINE__)[(condition) ? 1 : -1]
#endif

BINE_UPSCALER_STATIC_ASSERT(sizeof(bine_upscaler_image_t) == 48u,
                            "upscaler image: stable v1 size on x86-64 and x86-32");
BINE_UPSCALER_STATIC_ASSERT(offsetof(bine_upscaler_image_t, image) == 8u,
                            "upscaler image: handles start after the two uint32_t ABI fields");
BINE_UPSCALER_STATIC_ASSERT(offsetof(bine_upscaler_image_t, reserved) == 44u,
                            "upscaler image: reserved is the last uint32_t");
BINE_UPSCALER_STATIC_ASSERT(offsetof(bine_upscaler_dispatch_t, color) ==
                                8u + sizeof(VkCommandBuffer),
                            "upscaler dispatch: colour follows the command buffer");
BINE_UPSCALER_STATIC_ASSERT(offsetof(bine_upscaler_dispatch_t, output) ==
                                offsetof(bine_upscaler_dispatch_t, color) + 4u * 48u,
                            "upscaler dispatch: output at the same relative offset on both ABIs");
BINE_UPSCALER_STATIC_ASSERT(offsetof(bine_upscaler_dispatch_t, render_width) ==
                                offsetof(bine_upscaler_dispatch_t, output) + 48u,
                            "upscaler dispatch: extents follow the five image slots");
BINE_UPSCALER_STATIC_ASSERT(offsetof(bine_upscaler_dispatch_t, frame_index_u64) % 8u == 0u,
                            "upscaler dispatch: frame_index_u64 must be 8-byte aligned");
BINE_UPSCALER_STATIC_ASSERT(offsetof(bine_upscaler_dispatch_t, reserved2) ==
                                offsetof(bine_upscaler_dispatch_t, frame_index_u64) + 36u,
                            "upscaler dispatch: metadata tail must stay packed");
BINE_UPSCALER_STATIC_ASSERT(offsetof(bine_upscaler_dispatch_t, exposure) ==
                                offsetof(bine_upscaler_dispatch_t, reserved2) + 4u,
                            "upscaler dispatch: exposure follows reserved2");
BINE_UPSCALER_STATIC_ASSERT(sizeof(bine_upscaler_dispatch_t) ==
                                offsetof(bine_upscaler_dispatch_t, transparency_compose) + 48u,
                            "upscaler dispatch: no hidden tail padding after transparency_compose");
BINE_UPSCALER_STATIC_ASSERT(sizeof(bine_upscaler_host_v1_t) == 80u,
                            "upscaler host v1: stable size on x86-64 and x86-32");
BINE_UPSCALER_STATIC_ASSERT(sizeof(bine_upscaler_backend_v1_t) == 48u,
                            "upscaler backend v1: stable size on x86-64 and x86-32");
#undef BINE_UPSCALER_STATIC_ASSERT

/* --- helpers ------------------------------------------------------------- */
static inline void bine_upscaler_zero(void *memory, size_t size) {
    unsigned char *bytes = (unsigned char *)memory;
    size_t index;
    for (index = 0; index < size; ++index) {
        bytes[index] = 0;
    }
}

static inline void bine_upscaler_image_init(bine_upscaler_image_t *image) {
    if (image == NULL) {
        return;
    }
    bine_upscaler_zero(image, sizeof(*image));
    image->struct_size = (uint32_t)sizeof(*image);
    image->abi_version = BINE_UPSCALER_BACKEND_ABI_VERSION;
    image->image = VK_NULL_HANDLE;
    image->view = VK_NULL_HANDLE;
    image->format = VK_FORMAT_UNDEFINED;
    image->layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

static inline void bine_upscaler_dispatch_init(bine_upscaler_dispatch_t *dispatch) {
    if (dispatch == NULL) {
        return;
    }
    bine_upscaler_zero(dispatch, sizeof(*dispatch));
    dispatch->struct_size = (uint32_t)sizeof(*dispatch);
    dispatch->abi_version = BINE_UPSCALER_BACKEND_ABI_VERSION;
    bine_upscaler_image_init(&dispatch->color);
    bine_upscaler_image_init(&dispatch->depth);
    bine_upscaler_image_init(&dispatch->motion);
    bine_upscaler_image_init(&dispatch->reactive);
    bine_upscaler_image_init(&dispatch->output);
    bine_upscaler_image_init(&dispatch->exposure);
    bine_upscaler_image_init(&dispatch->transparency_compose);
}

static inline uint64_t bine_upscaler_dispatch_frame_index(const bine_upscaler_dispatch_t *dispatch) {
    if (dispatch == NULL) {
        return 0u;
    }
    if (dispatch->struct_size >=
        (uint32_t)(offsetof(bine_upscaler_dispatch_t, frame_index_u64) + sizeof(uint64_t))) {
        return dispatch->frame_index_u64;
    }
    return (uint64_t)dispatch->frame_index;
}

/* Whether an image slot names a usable image (both handles non-null, non-zero extent). */
static inline int bine_upscaler_image_usable(const bine_upscaler_image_t *image) {
    return image != NULL && image->image != VK_NULL_HANDLE && image->view != VK_NULL_HANDLE &&
           image->width != 0 && image->height != 0;
}

/* A backend interface a host may call: version and size match and it declared READY. */
static inline int bine_upscaler_backend_usable(const bine_upscaler_backend_v1_t *backend) {
    if (backend == NULL || backend->struct_size < sizeof(bine_upscaler_backend_v1_t)) {
        return 0;
    }
    return backend->abi_version == BINE_UPSCALER_BACKEND_ABI_VERSION &&
           backend->status == (uint32_t)BINE_UPSCALER_BACKEND_READY && backend->init != NULL &&
           backend->shutdown != NULL && backend->dispatch != NULL;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BINE_UPSCALER_BACKEND_ABI_H */
