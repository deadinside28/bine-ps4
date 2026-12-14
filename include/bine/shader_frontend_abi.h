/* SPDX-FileCopyrightText: Copyright 2026 bine contributors
 * SPDX-License-Identifier: 0BSD
 *
 * bine-sdk: C99 Shader Frontend ABI (`include/bine/shader_frontend_abi.h`).
 *
 * Versioned C99 ABI for attaching an external shader frontend (e.g. PS4/GCN, Wave32, DXBC/DXIL)
 * to the platform-neutral bine shader core (`RegisterModel` / `IShaderFrontend`) and background
 * shader archive precompiler.
 *
 * Pure C99 POD layout with identical 32-bit and 64-bit offsets/sizes via `BINE_PTR_FIELD`.
 */
#ifndef BINE_SHADER_FRONTEND_ABI_H
#define BINE_SHADER_FRONTEND_ABI_H

#include "base.h"

BINE_EXTERN_C_BEGIN

#define BINE_SHADER_FRONTEND_ABI_VERSION 1u
#define BINE_SHADER_FRONTEND_MAX_REG_BANKS 8u
#define BINE_SHADER_FRONTEND_INVALID_VAR 0xFFFFu
#define BINE_SHADER_FRONTEND_ENTRY_SYMBOL "BineShaderFrontendGetVtable"

/* Shader IR value types matching `Ir::Type` in the neutral shader core. */
typedef enum BineShaderIrType {
    BINE_SHADER_TYPE_UNDEFINED = 0,
    BINE_SHADER_TYPE_U1        = 1,
    BINE_SHADER_TYPE_U8        = 2,
    BINE_SHADER_TYPE_U16       = 3,
    BINE_SHADER_TYPE_U32       = 4,
    BINE_SHADER_TYPE_U64       = 5,
    BINE_SHADER_TYPE_B32       = 6,
    BINE_SHADER_TYPE_B64       = 7,
    BINE_SHADER_TYPE_F16       = 8,
    BINE_SHADER_TYPE_F32       = 9,
    BINE_SHADER_TYPE_F64       = 10
} BineShaderIrType;

#define BINE_SHADER_FRONTEND_F16 BINE_SHADER_TYPE_F16

/* Logical shader stage matching platform-neutral pipeline stages. */
typedef enum BineShaderStageKind {
    BINE_SHADER_STAGE_VERTEX       = 0,
    BINE_SHADER_STAGE_FRAGMENT     = 1,
    BINE_SHADER_STAGE_COMPUTE      = 2,
    BINE_SHADER_STAGE_GEOMETRY     = 3,
    BINE_SHADER_STAGE_TESS_CONTROL = 4,
    BINE_SHADER_STAGE_TESS_EVAL    = 5
} BineShaderStageKind;

/* Neutral resource binding kinds (replaces Gcn::Buffer/Sampler/Image leaks in core ABI). */
typedef enum BineShaderResourceKind {
    BINE_SHADER_RESOURCE_UNKNOWN       = 0,
    BINE_SHADER_RESOURCE_CONSTANT_BUF  = 1,
    BINE_SHADER_RESOURCE_STORAGE_BUF   = 2,
    BINE_SHADER_RESOURCE_TEXEL_BUF     = 3,
    BINE_SHADER_RESOURCE_SAMPLED_IMAGE = 4,
    BINE_SHADER_RESOURCE_STORAGE_IMAGE = 5,
    BINE_SHADER_RESOURCE_SAMPLER       = 6,
    BINE_SHADER_RESOURCE_SHARED        = 7,
    BINE_SHADER_RESOURCE_GDS           = 8
} BineShaderResourceKind;

/* Resource usage bitmask matching `GcnV2::Core::ResourceUsage`. */
typedef enum BineShaderResourceUsage {
    BINE_SHADER_USAGE_READ              = 0x0001u,
    BINE_SHADER_USAGE_WRITE             = 0x0002u,
    BINE_SHADER_USAGE_ATOMIC            = 0x0004u,
    BINE_SHADER_USAGE_SAMPLE            = 0x0008u,
    BINE_SHADER_USAGE_GATHER            = 0x0010u,
    BINE_SHADER_USAGE_LOAD              = 0x0020u,
    BINE_SHADER_USAGE_STORE             = 0x0040u,
    BINE_SHADER_USAGE_QUERY             = 0x0080u,
    BINE_SHADER_USAGE_COMPARE           = 0x0100u,
    BINE_SHADER_USAGE_FORMATTED         = 0x0200u,
    BINE_SHADER_USAGE_TYPED             = 0x0400u,
    BINE_SHADER_USAGE_R128              = 0x0800u,
    BINE_SHADER_USAGE_ARRAY             = 0x1000u,
    BINE_SHADER_USAGE_GATHER_LEVEL_ZERO = 0x2000u
} BineShaderResourceUsage;

/* Image dimensionality matching `GcnV2::Core::ImageDim`. */
typedef enum BineShaderImageDim {
    BINE_SHADER_IMAGE_DIM_1D = 0,
    BINE_SHADER_IMAGE_DIM_2D = 1,
    BINE_SHADER_IMAGE_DIM_3D = 2
} BineShaderImageDim;

/* Sampled texel numeric class matching `GcnV2::Core::SampleClass`. */
typedef enum BineShaderSampleClass {
    BINE_SHADER_SAMPLE_CLASS_FLOAT = 0,
    BINE_SHADER_SAMPLE_CLASS_UINT  = 1,
    BINE_SHADER_SAMPLE_CLASS_SINT  = 2
} BineShaderSampleClass;

/* Component swizzle mapping matching `GcnV2::Core::ComponentSwizzle`. */
typedef enum BineShaderComponentSwizzle {
    BINE_SHADER_SWIZZLE_ZERO  = 0,
    BINE_SHADER_SWIZZLE_ONE   = 1,
    BINE_SHADER_SWIZZLE_RED   = 4,
    BINE_SHADER_SWIZZLE_GREEN = 5,
    BINE_SHADER_SWIZZLE_BLUE  = 6,
    BINE_SHADER_SWIZZLE_ALPHA = 7
} BineShaderComponentSwizzle;

/* System value kind matching `GcnV2::Core::SystemValueKind`. */
typedef enum BineShaderSystemValueKind {
    BINE_SHADER_SYSVAL_NONE                   = 0,
    BINE_SHADER_SYSVAL_POSITION               = 1,
    BINE_SHADER_SYSVAL_FRAG_COORD             = 2,
    BINE_SHADER_SYSVAL_FRONT_FACING           = 3,
    BINE_SHADER_SYSVAL_INVOCATION_ID          = 4,
    BINE_SHADER_SYSVAL_VERTEX_ID              = 5,
    BINE_SHADER_SYSVAL_INSTANCE_ID            = 6,
    BINE_SHADER_SYSVAL_PRIMITIVE_ID           = 7,
    BINE_SHADER_SYSVAL_TESS_COORD             = 8,
    BINE_SHADER_SYSVAL_POINT_SIZE             = 9,
    BINE_SHADER_SYSVAL_LAYER                  = 10,
    BINE_SHADER_SYSVAL_VIEWPORT_INDEX         = 11,
    BINE_SHADER_SYSVAL_CLIP_DISTANCE          = 12,
    BINE_SHADER_SYSVAL_CULL_DISTANCE          = 13,
    BINE_SHADER_SYSVAL_SAMPLE_ID              = 14,
    BINE_SHADER_SYSVAL_SAMPLE_MASK            = 15,
    BINE_SHADER_SYSVAL_LOCAL_INVOCATION_ID    = 16,
    BINE_SHADER_SYSVAL_WORKGROUP_ID           = 17,
    BINE_SHADER_SYSVAL_LOCAL_INVOCATION_INDEX = 18,
    BINE_SHADER_SYSVAL_SUBGROUP_LANE          = 19,
    BINE_SHADER_SYSVAL_BASE_VERTEX            = 20,
    BINE_SHADER_SYSVAL_BASE_INSTANCE          = 21,
    BINE_SHADER_SYSVAL_ANCILLARY              = 22
} BineShaderSystemValueKind;

/* Numeric format matching `GcnV2::Core::NumericFormat`. */
typedef enum BineShaderNumericFormat {
    BINE_SHADER_NUMERIC_FORMAT_UNKNOWN  = 0,
    BINE_SHADER_NUMERIC_FORMAT_UNORM    = 1,
    BINE_SHADER_NUMERIC_FORMAT_SNORM    = 2,
    BINE_SHADER_NUMERIC_FORMAT_USCALED  = 3,
    BINE_SHADER_NUMERIC_FORMAT_SSCALED  = 4,
    BINE_SHADER_NUMERIC_FORMAT_UINT     = 5,
    BINE_SHADER_NUMERIC_FORMAT_SINT     = 6,
    BINE_SHADER_NUMERIC_FORMAT_SRGB     = 7,
    BINE_SHADER_NUMERIC_FORMAT_FLOAT    = 8,
    BINE_SHADER_NUMERIC_FORMAT_SNORM_NZ = 9
} BineShaderNumericFormat;

/* Number conversion mode matching `GcnV2::Core::NumberConversion`. */
typedef enum BineShaderNumberConversion {
    BINE_SHADER_NUM_CONV_NONE             = 0,
    BINE_SHADER_NUM_CONV_UINT_TO_USCALED  = 1,
    BINE_SHADER_NUM_CONV_SINT_TO_SSCALED  = 2,
    BINE_SHADER_NUM_CONV_UNORM_TO_UBNORM  = 3,
    BINE_SHADER_NUM_CONV_SINT8_TO_SNORM_NZ  = 4,
    BINE_SHADER_NUM_CONV_SINT16_TO_SNORM_NZ = 5,
    BINE_SHADER_NUM_CONV_UINT32_TO_UNORM  = 6,
    BINE_SHADER_NUM_CONV_SRGB_TO_NORM     = 7
} BineShaderNumberConversion;

/* Storage image format class matching `GcnV2::Core::ImageFormatClass`. */
typedef enum BineShaderImageFormatClass {
    BINE_SHADER_IMAGE_FMT_UNKNOWN   = 0,
    BINE_SHADER_IMAGE_FMT_R32_UINT  = 1,
    BINE_SHADER_IMAGE_FMT_R32_SINT  = 2,
    BINE_SHADER_IMAGE_FMT_R32_FLOAT = 3
} BineShaderImageFormatClass;

/* Bindless image class matching `GcnV2::Core::BindlessImageClass`. */
typedef enum BineShaderBindlessImageClass {
    BINE_SHADER_BINDLESS_PLAIN_2D       = 0x00u,
    BINE_SHADER_BINDLESS_ARRAY_2D       = 0x01u,
    BINE_SHADER_BINDLESS_DEPTH_2D       = 0x02u,
    BINE_SHADER_BINDLESS_DEPTH_2D_ARRAY = 0x03u,
    BINE_SHADER_BINDLESS_UINT_2D        = 0x04u,
    BINE_SHADER_BINDLESS_UINT_2D_ARRAY  = 0x05u,
    BINE_SHADER_BINDLESS_SINT_2D        = 0x06u,
    BINE_SHADER_BINDLESS_SINT_2D_ARRAY  = 0x07u,
    BINE_SHADER_BINDLESS_FLOAT_1D       = 0x08u,
    BINE_SHADER_BINDLESS_FLOAT_1D_ARRAY = 0x09u,
    BINE_SHADER_BINDLESS_UINT_1D        = 0x0Au,
    BINE_SHADER_BINDLESS_UINT_1D_ARRAY  = 0x0Bu,
    BINE_SHADER_BINDLESS_SINT_1D        = 0x0Cu,
    BINE_SHADER_BINDLESS_SINT_1D_ARRAY  = 0x0Du,
    BINE_SHADER_BINDLESS_FLOAT_3D       = 0x0Eu,
    BINE_SHADER_BINDLESS_UINT_3D        = 0x0Fu,
    BINE_SHADER_BINDLESS_SINT_3D        = 0x10u,
    BINE_SHADER_BINDLESS_COUNT          = 0x11u
} BineShaderBindlessImageClass;

/* Stage input interpolation mode matching `GcnV2::Core::InterpMode`. */
typedef enum BineShaderInterpMode {
    BINE_SHADER_INTERP_SMOOTH         = 0,
    BINE_SHADER_INTERP_NO_PERSPECTIVE = 1,
    BINE_SHADER_INTERP_FLAT           = 2,
    BINE_SHADER_INTERP_PER_VERTEX     = 3
} BineShaderInterpMode;

/* Stage input interpolation location matching `GcnV2::Core::InterpLocation`. */
typedef enum BineShaderInterpLocation {
    BINE_SHADER_INTERP_LOC_CENTER   = 0,
    BINE_SHADER_INTERP_LOC_NONE     = 0,
    BINE_SHADER_INTERP_LOC_CENTROID = 1,
    BINE_SHADER_INTERP_LOC_SAMPLE   = 2
} BineShaderInterpLocation;

/* Attribute numeric class matching `GcnV2::Core::NumericClass`. */
typedef enum BineShaderNumericClass {
    BINE_SHADER_NUMERIC_CLASS_FLOAT = 0,
    BINE_SHADER_NUMERIC_CLASS_SINT  = 1,
    BINE_SHADER_NUMERIC_CLASS_UINT  = 2
} BineShaderNumericClass;

/* Color export format matching `GcnV2::Core::ColorExportFormat`. */
typedef enum BineShaderColorExportFormat {
    BINE_SHADER_COLOR_EXPORT_ZERO         = 0,
    BINE_SHADER_COLOR_EXPORT_R32          = 1,
    BINE_SHADER_COLOR_EXPORT_GR32         = 2,
    BINE_SHADER_COLOR_EXPORT_AR32         = 3,
    BINE_SHADER_COLOR_EXPORT_ABGR_FP16    = 4,
    BINE_SHADER_COLOR_EXPORT_ABGR_UNORM16 = 5,
    BINE_SHADER_COLOR_EXPORT_ABGR_SNORM16 = 6,
    BINE_SHADER_COLOR_EXPORT_ABGR_UINT16  = 7,
    BINE_SHADER_COLOR_EXPORT_ABGR_SINT16  = 8,
    BINE_SHADER_COLOR_EXPORT_ABGR_32      = 9
} BineShaderColorExportFormat;

/* Export slot output kind matching `GcnV2::Core::ExportOutputKind`. */
typedef enum BineShaderExportOutputKind {
    BINE_SHADER_EXPORT_OUTPUT_NONE           = 0,
    BINE_SHADER_EXPORT_OUTPUT_POINT_SIZE     = 1,
    BINE_SHADER_EXPORT_OUTPUT_LAYER          = 2,
    BINE_SHADER_EXPORT_OUTPUT_VIEWPORT_INDEX = 3,
    BINE_SHADER_EXPORT_OUTPUT_CLIP_DISTANCE  = 4,
    BINE_SHADER_EXPORT_OUTPUT_CULL_DISTANCE  = 5
} BineShaderExportOutputKind;

/* Tessellation primitive domain matching `GcnV2::Core::TessPrimitive`. */
typedef enum BineShaderTessPrimitive {
    BINE_SHADER_TESS_PRIM_ISOLINE  = 0,
    BINE_SHADER_TESS_PRIM_TRIANGLE = 1,
    BINE_SHADER_TESS_PRIM_QUAD     = 2
} BineShaderTessPrimitive;

/* Tessellation spacing mode matching `GcnV2::Core::TessSpacing`. */
typedef enum BineShaderTessSpacing {
    BINE_SHADER_TESS_SPACING_EQUAL           = 0,
    BINE_SHADER_TESS_SPACING_FRACTIONAL_ODD  = 1,
    BINE_SHADER_TESS_SPACING_FRACTIONAL_EVEN = 2
} BineShaderTessSpacing;

/* Tessellation winding order matching `GcnV2::Core::TessWinding`. */
typedef enum BineShaderTessWinding {
    BINE_SHADER_TESS_WINDING_CCW = 0,
    BINE_SHADER_TESS_WINDING_CW  = 1
} BineShaderTessWinding;

/* Geometry shader input primitive matching `GcnV2::Core::GeomInputPrim`. */
typedef enum BineShaderGeomInputPrim {
    BINE_SHADER_GEOM_IN_POINTS              = 0,
    BINE_SHADER_GEOM_IN_LINES               = 1,
    BINE_SHADER_GEOM_IN_LINES_ADJACENCY     = 2,
    BINE_SHADER_GEOM_IN_TRIANGLES           = 3,
    BINE_SHADER_GEOM_IN_TRIANGLES_ADJACENCY = 4
} BineShaderGeomInputPrim;

/* Geometry shader output primitive matching `GcnV2::Core::GeomOutputPrim`. */
typedef enum BineShaderGeomOutputPrim {
    BINE_SHADER_GEOM_OUT_POINTS         = 0,
    BINE_SHADER_GEOM_OUT_LINE_STRIP     = 1,
    BINE_SHADER_GEOM_OUT_TRIANGLE_STRIP = 2
} BineShaderGeomOutputPrim;

/* Flat register bank description compatible with `GcnV2::Ir::RegBankDesc`. */
typedef struct BineShaderRegBankDesc {
    uint8_t id;
    uint8_t is_uniform;
    uint16_t count;
    uint16_t base_var;
    uint16_t reserved0;
    uint32_t value_type; /* BineShaderIrType */
    uint32_t reserved1;
    BINE_PTR_FIELD(const char *, name_prefix);
} BineShaderRegBankDesc;

BINE_STATIC_ASSERT(sizeof(BineShaderRegBankDesc) == 24u,
                   "BineShaderRegBankDesc must be 24 bytes");
BINE_STATIC_ASSERT(offsetof(BineShaderRegBankDesc, name_prefix) == 16u,
                   "BineShaderRegBankDesc::name_prefix must be at offset 16");

/* Flat register model compatible with `GcnV2::Ir::RegisterModel`. */
typedef struct BineShaderRegisterModel {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t native_wave_size; /* 32 or 64 */
    uint8_t bank_count;
    uint8_t reserved0;
    uint16_t exec_var;
    uint16_t cond_var;
    uint16_t carry_var;
    uint16_t aux_var;
    uint16_t total_vars;
    BineShaderRegBankDesc banks[BINE_SHADER_FRONTEND_MAX_REG_BANKS];
} BineShaderRegisterModel;

BINE_STATIC_ASSERT(sizeof(BineShaderRegisterModel) == 216u,
                   "BineShaderRegisterModel must be 216 bytes");
BINE_STATIC_ASSERT(offsetof(BineShaderRegisterModel, banks) == 24u,
                   "BineShaderRegisterModel::banks must be at offset 24");

/* Platform-neutral shader resource slot description. */
typedef struct BineShaderResourceDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t slot;
    uint32_t kind;       /* BineShaderResourceKind */
    uint32_t usage_mask;
    uint32_t vk_format;  /* VkFormat numeric value */
    uint32_t image_dim;
    uint32_t sample_class;
    uint32_t comp_swizzle[4];
    uint64_t opaque_frontend_key;
} BineShaderResourceDesc;

BINE_STATIC_ASSERT(sizeof(BineShaderResourceDesc) == 56u,
                   "BineShaderResourceDesc must be 56 bytes");
BINE_STATIC_ASSERT(offsetof(BineShaderResourceDesc, opaque_frontend_key) == 48u,
                   "BineShaderResourceDesc::opaque_frontend_key must be at offset 48");

/* Neutral stage interface & compilation input/output metadata. */
typedef struct BineShaderStageDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t stage; /* BineShaderStageKind */
    uint32_t wave_size;
    uint64_t program_hash;
    uint32_t input_mask;
    uint32_t output_mask;
    uint32_t shared_memory_bytes;
    uint32_t workgroup_size[3];
    uint32_t flags;
    uint32_t reserved;
    BineShaderRegisterModel register_model;
} BineShaderStageDesc;

BINE_STATIC_ASSERT(sizeof(BineShaderStageDesc) == 272u, "BineShaderStageDesc must be 272 bytes");
BINE_STATIC_ASSERT(offsetof(BineShaderStageDesc, register_model) == 56u,
                   "BineShaderStageDesc::register_model must be at offset 56");

typedef void (*BineShaderScanOnProgramFn)(void *user_data, uint64_t program_hash,
                                          uint32_t stage_hint, const void *code_bytes,
                                          uint64_t code_size);
typedef void (*BineShaderScanOnProgressFn)(void *user_data, uint64_t scanned, uint64_t total);

/* Archive scan callbacks used by background GPL precompilation without core knowing archive formats. */
typedef struct BineShaderArchiveScanCallbacks {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineShaderScanOnProgramFn, on_program);
    BINE_PTR_FIELD(BineShaderScanOnProgressFn, on_progress);
    BINE_PTR_FIELD(void *, user_data);
} BineShaderArchiveScanCallbacks;

BINE_STATIC_ASSERT(sizeof(BineShaderArchiveScanCallbacks) == 32u,
                   "BineShaderArchiveScanCallbacks must be 32 bytes");

typedef int (*BineShaderGetRegModelFn)(uint32_t wave_size, BineShaderRegisterModel *out_model);
typedef int (*BineShaderDescribeStageFn)(const void *code_bytes, uint64_t code_size,
                                         uint32_t stage_hint, BineShaderStageDesc *out_desc);
typedef int (*BineShaderTranslateToIrFn)(const void *code_bytes, uint64_t code_size,
                                         uint32_t stage_hint, void *core_ir_builder,
                                         BineShaderResourceDesc *out_resources,
                                         uint32_t max_resources, uint32_t *out_resource_count);
typedef int (*BineShaderScanArchivesFn)(const char *game_dir,
                                         const BineShaderArchiveScanCallbacks *callbacks);

/* Versioned vtable implemented by an external shader frontend (e.g. PS4 GCN frontend). */
typedef struct BineShaderFrontendVtable {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const char *, frontend_name);
    BINE_PTR_FIELD(BineShaderGetRegModelFn, get_register_model);
    BINE_PTR_FIELD(BineShaderDescribeStageFn, describe_stage);
    BINE_PTR_FIELD(BineShaderTranslateToIrFn, translate_to_ir);
    BINE_PTR_FIELD(BineShaderScanArchivesFn, scan_archive_shaders);
    BINE_PTR_FIELD(void *, user_data);
} BineShaderFrontendVtable;

BINE_STATIC_ASSERT(sizeof(BineShaderFrontendVtable) == 56u,
                   "BineShaderFrontendVtable must be 56 bytes");
BINE_STATIC_ASSERT(offsetof(BineShaderFrontendVtable, translate_to_ir) == 32u,
                   "BineShaderFrontendVtable::translate_to_ir must be at offset 32");

static inline void bine_shader_register_model_init(BineShaderRegisterModel *model) {
    if (model == NULL) {
        return;
    }
    bine_base_zero(model, sizeof(*model));
    model->struct_size = (uint32_t)sizeof(*model);
    model->abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
    model->native_wave_size = 64u;
    model->exec_var = BINE_SHADER_FRONTEND_INVALID_VAR;
    model->cond_var = BINE_SHADER_FRONTEND_INVALID_VAR;
    model->carry_var = BINE_SHADER_FRONTEND_INVALID_VAR;
    model->aux_var = BINE_SHADER_FRONTEND_INVALID_VAR;
}

static inline void bine_shader_resource_desc_init(BineShaderResourceDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
}

/* Optional packed metadata inside `BineShaderResourceDesc` (preserves 56-byte ABI layout). */
#define BINE_SHADER_RES_DIM_MASK           0xFFu
#define BINE_SHADER_RES_STORAGE_FMT_SHIFT  8u
#define BINE_SHADER_RES_STORAGE_FMT_MASK   0xFFu
#define BINE_SHADER_RES_SET_SHIFT          16u
#define BINE_SHADER_RES_SET_MASK           0xFFu
#define BINE_SHADER_RES_HAS_SET_BIT        (1u << 24u)
#define BINE_SHADER_RES_ARRAYED_BIT        (1u << 25u)
#define BINE_SHADER_RES_CUBE_COORDS_BIT    (1u << 26u)
#define BINE_SHADER_RES_IS_SRGB_BIT        (1u << 27u)

#define BINE_SHADER_RES_SAMPLE_CLASS_MASK  0xFFu
#define BINE_SHADER_RES_BINDING_SHIFT      8u
#define BINE_SHADER_RES_BINDING_MASK       0xFFFFu
#define BINE_SHADER_RES_HAS_BINDING_BIT    (1u << 24u)

static inline void bine_shader_resource_desc_set_binding(BineShaderResourceDesc *desc,
                                                         uint32_t descriptor_set,
                                                         uint32_t binding) {
    if (desc == NULL) {
        return;
    }
    desc->image_dim = (desc->image_dim & ~(BINE_SHADER_RES_SET_MASK << BINE_SHADER_RES_SET_SHIFT)) |
                      ((descriptor_set & BINE_SHADER_RES_SET_MASK) << BINE_SHADER_RES_SET_SHIFT) |
                      BINE_SHADER_RES_HAS_SET_BIT;
    desc->sample_class =
        (desc->sample_class & ~(BINE_SHADER_RES_BINDING_MASK << BINE_SHADER_RES_BINDING_SHIFT)) |
        ((binding & BINE_SHADER_RES_BINDING_MASK) << BINE_SHADER_RES_BINDING_SHIFT) |
        BINE_SHADER_RES_HAS_BINDING_BIT;
}

static inline void bine_shader_stage_desc_init(BineShaderStageDesc *desc) {
    if (desc == NULL) {
        return;
    }
    bine_base_zero(desc, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
    bine_shader_register_model_init(&desc->register_model);
}

static inline void bine_shader_archive_scan_callbacks_init(BineShaderArchiveScanCallbacks *cb) {
    if (cb == NULL) {
        return;
    }
    bine_base_zero(cb, sizeof(*cb));
    cb->struct_size = (uint32_t)sizeof(*cb);
    cb->abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
}

static inline void bine_shader_frontend_vtable_init(BineShaderFrontendVtable *vt) {
    if (vt == NULL) {
        return;
    }
    bine_base_zero(vt, sizeof(*vt));
    vt->struct_size = (uint32_t)sizeof(*vt);
    vt->abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
}

/* ==========================================================================================
 * Neutral Shader Core C99 ABI (`BineShaderCoreApi`) — Phase 2B physical split.
 * Allows external frontends (`bine-ps4`) to build CFG/IR, analyze motion/upscale hints,
 * and drive the neutral SPIR-V backend without including internal `bine` C++ headers.
 * ========================================================================================== */

#define BINE_SHADER_NO_VALUE 0xFFFFFFFFu
#define BINE_SHADER_NO_BLOCK 0xFFFFFFFFu
#define BINE_SHADER_NO_VAR   0xFFFFu
#define BINE_SHADER_NO_ARG   0xFFu
#define BINE_SHADER_NO_SLOT  0xFFFFFFFFu
#define BINE_GPL_MAX_COLOR_ATTACHMENTS 8u
#define BINE_GPL_MAX_SPEC_CONSTANTS  56u

typedef struct BineShaderCfgOpaque BineShaderCfgOpaque;
typedef BineShaderCfgOpaque *BineShaderCfgHandle;
typedef struct BineShaderIrOpaque BineShaderIrOpaque;
typedef BineShaderIrOpaque *BineShaderIrHandle;
typedef struct BineShaderIrUsesOpaque BineShaderIrUsesOpaque;
typedef BineShaderIrUsesOpaque *BineShaderIrUsesHandle;
typedef struct BineShaderSpvBuilderOpaque BineShaderSpvBuilderOpaque;
typedef BineShaderSpvBuilderOpaque *BineShaderSpvBuilderHandle;
typedef struct BineShaderSpvModuleOpaque BineShaderSpvModuleOpaque;
typedef BineShaderSpvModuleOpaque *BineShaderSpvModuleHandle;

/* Neutral CFG enums matching `GcnV2::Cfg`. */
typedef enum BineCfgFlowKind {
    BINE_CFG_FLOW_NORMAL           = 0,
    BINE_CFG_FLOW_BRANCH           = 1,
    BINE_CFG_FLOW_COND_BRANCH      = 2,
    BINE_CFG_FLOW_INDIRECT_JUMP    = 3,
    BINE_CFG_FLOW_INDIRECT_CALL    = 4,
    BINE_CFG_FLOW_GET_PC           = 5,
    BINE_CFG_FLOW_END_PROGRAM      = 6,
    BINE_CFG_FLOW_UNSUPPORTED_FORK = 7
} BineCfgFlowKind;

typedef enum BineCfgBranchCond {
    BINE_CFG_BRANCH_NONE         = 0,
    BINE_CFG_BRANCH_COND_ZERO    = 1,
    BINE_CFG_BRANCH_COND_NONZERO = 2,
    BINE_CFG_BRANCH_CARRY_ZERO   = 3,
    BINE_CFG_BRANCH_CARRY_NONZERO= 4,
    BINE_CFG_BRANCH_EXEC_ZERO    = 5,
    BINE_CFG_BRANCH_EXEC_NONZERO = 6,
    BINE_CFG_BRANCH_LANE_TRUE    = 7,
    BINE_CFG_BRANCH_LANE_FALSE   = 8,
    BINE_CFG_BRANCH_INDIRECT     = 9,
    BINE_CFG_BRANCH_END          = 10
} BineCfgBranchCond;

typedef enum BineCfgExecOpKind {
    BINE_CFG_EXEC_NONE          = 0,
    BINE_CFG_EXEC_COMPARE_WRITE = 1,
    BINE_CFG_EXEC_SAVE_AND_MASK = 2,
    BINE_CFG_EXEC_SAVE_OTHER    = 3,
    BINE_CFG_EXEC_AND_MASK      = 4,
    BINE_CFG_EXEC_AND_NOT_MASK  = 5,
    BINE_CFG_EXEC_OR_RESTORE    = 6,
    BINE_CFG_EXEC_MOV_RESTORE   = 7,
    BINE_CFG_EXEC_XOR_FLIP      = 8,
    BINE_CFG_EXEC_OTHER_WRITE   = 9
} BineCfgExecOpKind;

typedef enum BineCfgFlowOpKind {
    BINE_CFG_OP_NONE        = 0,
    BINE_CFG_OP_UNIFORM_REG = 1,
    BINE_CFG_OP_VECTOR_REG  = 2,
    BINE_CFG_OP_EXEC        = 3,
    BINE_CFG_OP_CARRY       = 4,
    BINE_CFG_OP_COND        = 5,
    BINE_CFG_OP_AUX         = 6,
    BINE_CFG_OP_ALL_ONES    = 7,
    BINE_CFG_OP_OTHER       = 8
} BineCfgFlowOpKind;

typedef enum BineCfgEdgeKind {
    BINE_CFG_EDGE_FALLTHROUGH       = 0,
    BINE_CFG_EDGE_TAKEN             = 1,
    BINE_CFG_EDGE_CONDITIONAL_TRUE  = 2,
    BINE_CFG_EDGE_CONDITIONAL_FALSE = 3,
    BINE_CFG_EDGE_INDIRECT          = 4,
    BINE_CFG_EDGE_END               = 5
} BineCfgEdgeKind;

enum BineCfgFlowFlags {
    BINE_CFG_FLOW_FLAG_READS_RAW_EXEC         = 1u << 0,
    BINE_CFG_FLOW_FLAG_UNIFORM_MOV            = 1u << 1,
    BINE_CFG_FLOW_FLAG_NOP_OR_WAIT            = 1u << 2,
    BINE_CFG_FLOW_FLAG_FORBIDDEN_CROSS_LANE   = 1u << 3,
    BINE_CFG_FLOW_FLAG_WQM                    = 1u << 4,
    BINE_CFG_FLOW_FLAG_IMPLICIT_LOD_SAMPLE    = 1u << 5,
    BINE_CFG_FLOW_FLAG_WRITES_NON_VECTOR      = 1u << 6,
    BINE_CFG_FLOW_FLAG_EXPORT                 = 1u << 7,
    BINE_CFG_FLOW_FLAG_FRAGMENT_EXPORT        = 1u << 8,
    BINE_CFG_FLOW_FLAG_NULL_EXPORT            = 1u << 9,
    BINE_CFG_FLOW_FLAG_MEMORY_OR_RESOURCE     = 1u << 10,
    BINE_CFG_FLOW_FLAG_READS_ACTIVE_MASK_CNT  = 1u << 11
};

typedef struct BineCfgFlowInst {
    uint32_t length;
    uint32_t branch_target;
    uint8_t kind;        /* BineCfgFlowKind */
    uint8_t branch_cond; /* BineCfgBranchCond */
    uint8_t exec_op;     /* BineCfgExecOpKind */
    uint8_t dst_kind;    /* BineCfgFlowOpKind */
    uint16_t dst_reg;
    uint8_t dst_is_pair;
    uint8_t src_count;
    uint8_t src_kind[4];
    uint16_t src_reg[4];
    uint8_t src_is_pair[4];
    uint64_t scalar_defs[4];
    uint64_t scalar_uses[4];
    uint16_t vec_dsts[2];
    uint16_t vec_srcs[4];
    uint32_t flags; /* BineCfgFlowFlags */
} BineCfgFlowInst;

BINE_STATIC_ASSERT(sizeof(BineCfgFlowInst) == 112u, "BineCfgFlowInst must be 112 bytes");
BINE_STATIC_ASSERT(offsetof(BineCfgFlowInst, scalar_defs) == 32u,
                   "BineCfgFlowInst::scalar_defs must be at offset 32");

typedef struct BineCfgEdge {
    uint32_t target;
    uint8_t kind; /* BineCfgEdgeKind */
    uint8_t divergent;
    uint16_t reserved;
} BineCfgEdge;

BINE_STATIC_ASSERT(sizeof(BineCfgEdge) == 8u, "BineCfgEdge must be 8 bytes");

typedef struct BineCfgBlockInfo {
    uint32_t begin_pc;
    uint32_t end_pc;
    uint32_t begin_index;
    uint32_t end_index;
    uint32_t succ_count;
    uint32_t pred_count;
    uint8_t cond; /* BineCfgBranchCond */
    uint8_t divergent;
    uint8_t exec_write;
    uint8_t exec_restore;
    uint8_t unreachable;
    uint8_t reserved[3];
} BineCfgBlockInfo;

BINE_STATIC_ASSERT(sizeof(BineCfgBlockInfo) == 32u, "BineCfgBlockInfo must be 32 bytes");

typedef struct BineCfgTreeSummary {
    uint8_t fallback;
    uint8_t irreducible;
    uint8_t reserved[2];
    uint32_t ifs;
    uint32_t loops;
    uint32_t breaks;
    uint32_t continues;
    uint32_t state_machines;
} BineCfgTreeSummary;

BINE_STATIC_ASSERT(sizeof(BineCfgTreeSummary) == 24u, "BineCfgTreeSummary must be 24 bytes");

typedef struct BineCfgExecLiftStats {
    uint32_t if_candidates;
    uint32_t if_lifted;
    uint32_t if_else_lifted;
    uint32_t demote_lifted;
    uint32_t loop_candidates;
    uint32_t loop_lifted;
    uint32_t rejected_cross_lane;
    uint32_t rejected_live_out_sgpr;
    uint32_t rejected_wqm_sample;
    uint32_t rejected_exec_read;
    uint32_t rejected_exec_unbalanced;
    uint32_t rejected_shape;
} BineCfgExecLiftStats;

BINE_STATIC_ASSERT(sizeof(BineCfgExecLiftStats) == 48u, "BineCfgExecLiftStats must be 48 bytes");

/* Neutral SSA IR opcodes matching `GcnV2::Ir::Op` order. */
typedef enum BineShaderIrOp {
    BINE_IR_OP_UNDEF = 0,
    BINE_IR_OP_CONST,
    BINE_IR_OP_COPY,
    BINE_IR_OP_BITCAST,
    BINE_IR_OP_MAKE64,
    BINE_IR_OP_LO32,
    BINE_IR_OP_HI32,
    BINE_IR_OP_ZERO_EXTEND,
    BINE_IR_OP_SIGN_EXTEND,
    BINE_IR_OP_IADD,
    BINE_IR_OP_ISUB,
    BINE_IR_OP_IMUL,
    BINE_IR_OP_IMUL_HI,
    BINE_IR_OP_IMIN,
    BINE_IR_OP_IMAX,
    BINE_IR_OP_IABS,
    BINE_IR_OP_INEG,
    BINE_IR_OP_FADD,
    BINE_IR_OP_FSUB,
    BINE_IR_OP_FMUL,
    BINE_IR_OP_FFMA,
    BINE_IR_OP_FMIN,
    BINE_IR_OP_FMAX,
    BINE_IR_OP_FMIN3,
    BINE_IR_OP_FMAX3,
    BINE_IR_OP_FMED3,
    BINE_IR_OP_FNEG,
    BINE_IR_OP_FABS,
    BINE_IR_OP_FFLOOR,
    BINE_IR_OP_FCEIL,
    BINE_IR_OP_FTRUNC,
    BINE_IR_OP_FRND_NE,
    BINE_IR_OP_FFRACT,
    BINE_IR_OP_FEXP2,
    BINE_IR_OP_FLOG2,
    BINE_IR_OP_FRCP,
    BINE_IR_OP_FRSQRT,
    BINE_IR_OP_FSQRT,
    BINE_IR_OP_FSIN,
    BINE_IR_OP_FCOS,
    BINE_IR_OP_FLDEXP,
    BINE_IR_OP_FCONVERT,
    BINE_IR_OP_FIS_NAN,
    BINE_IR_OP_FIS_INF,
    BINE_IR_OP_FP_CLASS,
    BINE_IR_OP_FCMP,
    BINE_IR_OP_ICMP,
    BINE_IR_OP_AND,
    BINE_IR_OP_OR,
    BINE_IR_OP_XOR,
    BINE_IR_OP_NOT,
    BINE_IR_OP_SHL,
    BINE_IR_OP_SHR_L,
    BINE_IR_OP_SHR_A,
    BINE_IR_OP_BIT_REVERSE,
    BINE_IR_OP_BIT_COUNT,
    BINE_IR_OP_FIND_LSB,
    BINE_IR_OP_FIND_MSB,
    BINE_IR_OP_FIND_SMSB,
    BINE_IR_OP_BFE,
    BINE_IR_OP_BFI,
    BINE_IR_OP_BFM,
    BINE_IR_OP_ALIGN_BIT,
    BINE_IR_OP_ALIGN_BYTE,
    BINE_IR_OP_SAD_U32,
    BINE_IR_OP_SELECT,
    BINE_IR_OP_LANE_SELECT,
    BINE_IR_OP_LANE_MASK,
    BINE_IR_OP_LANE_REGION_BEGIN,
    BINE_IR_OP_LANE_REGION_END,
    BINE_IR_OP_BALLOT,
    BINE_IR_OP_QUAD_MASK,
    BINE_IR_OP_MBCNT,
    BINE_IR_OP_READ_LANE,
    BINE_IR_OP_READ_FIRST_LANE,
    BINE_IR_OP_WRITE_LANE,
    BINE_IR_OP_CVT_FTOI,
    BINE_IR_OP_CVT_FTOU,
    BINE_IR_OP_CVT_ITOF,
    BINE_IR_OP_CVT_UTOF,
    BINE_IR_OP_F32_TO_F16,
    BINE_IR_OP_F16_TO_F32,
    BINE_IR_OP_PACK_2XF16,
    BINE_IR_OP_UNPACK_F16,
    BINE_IR_OP_PACK_NORM_U16,
    BINE_IR_OP_PACK_NORM_I16,
    BINE_IR_OP_PACK_U16,
    BINE_IR_OP_PACK_I16,
    BINE_IR_OP_PACK_U8,
    BINE_IR_OP_SCALAR_LOAD,
    BINE_IR_OP_BUFFER_LOAD,
    BINE_IR_OP_BUFFER_STORE,
    BINE_IR_OP_BUFFER_ATOMIC,
    BINE_IR_OP_IMAGE_SAMPLE,
    BINE_IR_OP_IMAGE_GATHER,
    BINE_IR_OP_IMAGE_LOAD,
    BINE_IR_OP_IMAGE_STORE,
    BINE_IR_OP_IMAGE_ATOMIC,
    BINE_IR_OP_IMAGE_QUERY,
    BINE_IR_OP_SHARED_LOAD,
    BINE_IR_OP_SHARED_STORE,
    BINE_IR_OP_SHARED_ATOMIC,
    BINE_IR_OP_DATA_APPEND,
    BINE_IR_OP_DATA_CONSUME,
    BINE_IR_OP_EXPORT,
    BINE_IR_OP_INTERP,
    BINE_IR_OP_CACHE_OP,
    BINE_IR_OP_BARRIER,
    BINE_IR_OP_EMIT_VERTEX,
    BINE_IR_OP_END_PRIMITIVE,
    BINE_IR_OP_DEMOTE,
    BINE_IR_OP_OPAQUE,
    BINE_IR_OP_NOP,
    BINE_IR_OP_COUNT
} BineShaderIrOp;

typedef enum BineShaderIrFpCond {
    BINE_IR_FP_F = 0,
    BINE_IR_FP_LT,
    BINE_IR_FP_EQ,
    BINE_IR_FP_LE,
    BINE_IR_FP_GT,
    BINE_IR_FP_LG,
    BINE_IR_FP_GE,
    BINE_IR_FP_O,
    BINE_IR_FP_U,
    BINE_IR_FP_TRU,
    BINE_IR_FP_NLT,
    BINE_IR_FP_NLE,
    BINE_IR_FP_NGT,
    BINE_IR_FP_NGE,
    BINE_IR_FP_NLG
} BineShaderIrFpCond;

typedef enum BineShaderIrIntCond {
    BINE_IR_INT_EQ = 0,
    BINE_IR_INT_NE,
    BINE_IR_INT_LT,
    BINE_IR_INT_LE,
    BINE_IR_INT_GT,
    BINE_IR_INT_GE,
    BINE_IR_INT_F,
    BINE_IR_INT_TRU
} BineShaderIrIntCond;

enum BineShaderIrOpFlags {
    BINE_IR_FLAG_SIGNED        = 1u << 0,
    BINE_IR_FLAG_HIGH          = 1u << 1,
    BINE_IR_FLAG_ROUND_ZERO    = 1u << 2,
    BINE_IR_FLAG_ABS0          = 1u << 3,
    BINE_IR_FLAG_ABS1          = 1u << 4,
    BINE_IR_FLAG_ABS2          = 1u << 5,
    BINE_IR_FLAG_NEG0          = 1u << 6,
    BINE_IR_FLAG_NEG1          = 1u << 7,
    BINE_IR_FLAG_NEG2          = 1u << 8,
    BINE_IR_FLAG_CLAMP         = 1u << 9,
    BINE_IR_FLAG_OMOD_X2       = 1u << 10,
    BINE_IR_FLAG_OMOD_X4       = 1u << 11,
    BINE_IR_FLAG_OMOD_HALF     = 1u << 12,
    BINE_IR_FLAG_REGION_MERGE  = 1u << 13
};

typedef enum BineShaderValueKind {
    BINE_IR_VALUE_ENTRY = 0,
    BINE_IR_VALUE_INST  = 1,
    BINE_IR_VALUE_PHI   = 2
} BineShaderValueKind;

typedef enum BineShaderMemKind {
    BINE_IR_MEM_SCALAR_LOAD = 0,
    BINE_IR_MEM_BUFFER_LOAD,
    BINE_IR_MEM_BUFFER_STORE,
    BINE_IR_MEM_BUFFER_ATOMIC,
    BINE_IR_MEM_SWIZZLE,
    BINE_IR_MEM_IMAGE_SAMPLE,
    BINE_IR_MEM_IMAGE_GATHER,
    BINE_IR_MEM_IMAGE_LOAD,
    BINE_IR_MEM_IMAGE_STORE,
    BINE_IR_MEM_IMAGE_ATOMIC,
    BINE_IR_MEM_IMAGE_QUERY,
    BINE_IR_MEM_SHARED_LOAD,
    BINE_IR_MEM_SHARED_STORE,
    BINE_IR_MEM_SHARED_ATOMIC,
    BINE_IR_MEM_DATA_APPEND,
    BINE_IR_MEM_DATA_CONSUME,
    BINE_IR_MEM_EXPORT,
    BINE_IR_MEM_INTERP,
    BINE_IR_MEM_CLOCK,
    BINE_IR_MEM_CACHE_OP
} BineShaderMemKind;

typedef enum BineShaderMemSpace {
    BINE_IR_MEM_SPACE_CONSTANT = 0,
    BINE_IR_MEM_SPACE_GLOBAL,
    BINE_IR_MEM_SPACE_IMAGE,
    BINE_IR_MEM_SPACE_SHARED,
    BINE_IR_MEM_SPACE_GDS,
    BINE_IR_MEM_SPACE_EXPORT,
    BINE_IR_MEM_SPACE_INTERP,
    BINE_IR_MEM_SPACE_NONE
} BineShaderMemSpace;

enum BineShaderMemAccess {
    BINE_IR_MEM_ACCESS_READ   = 1u << 0,
    BINE_IR_MEM_ACCESS_WRITE  = 1u << 1,
    BINE_IR_MEM_ACCESS_ATOMIC = 1u << 2
};

enum BineShaderMemFlags {
    BINE_IR_MEM_OFFEN      = 1u << 0,
    BINE_IR_MEM_IDXEN      = 1u << 1,
    BINE_IR_MEM_ADDR64     = 1u << 2,
    BINE_IR_MEM_LDS        = 1u << 3,
    BINE_IR_MEM_GLC        = 1u << 4,
    BINE_IR_MEM_SLC        = 1u << 5,
    BINE_IR_MEM_TFE        = 1u << 6,
    BINE_IR_MEM_LWE        = 1u << 7,
    BINE_IR_MEM_UNRM       = 1u << 8,
    BINE_IR_MEM_R128       = 1u << 9,
    BINE_IR_MEM_IMM_OFFSET = 1u << 10,
    BINE_IR_MEM_DUAL       = 1u << 11,
    BINE_IR_MEM_GDS        = 1u << 12,
    BINE_IR_MEM_STRIDE     = 1u << 13,
    BINE_IR_MEM_SRC2       = 1u << 14,
    BINE_IR_MEM_SIGNED     = 1u << 15,
    BINE_IR_MEM_TYPED      = 1u << 16,
    BINE_IR_MEM_FORMATTED  = 1u << 17,
    BINE_IR_MEM_COMPARE    = 1u << 18,
    BINE_IR_MEM_COMPR      = 1u << 19,
    BINE_IR_MEM_DONE       = 1u << 20,
    BINE_IR_MEM_VM         = 1u << 21,
    BINE_IR_MEM_DA         = 1u << 22
};

enum BineShaderImageMods {
    BINE_IR_IMAGE_MOD_LOD               = 1u << 0,
    BINE_IR_IMAGE_MOD_LOD_BIAS          = 1u << 1,
    BINE_IR_IMAGE_MOD_LOD_CLAMP         = 1u << 2,
    BINE_IR_IMAGE_MOD_DERIVATIVE        = 1u << 3,
    BINE_IR_IMAGE_MOD_COARSE_DERIVATIVE = 1u << 4,
    BINE_IR_IMAGE_MOD_LEVEL0            = 1u << 5,
    BINE_IR_IMAGE_MOD_PCF               = 1u << 6,
    BINE_IR_IMAGE_MOD_OFFSET            = 1u << 7
};

typedef struct BineShaderValueInfo {
    uint8_t type; /* BineShaderIrType */
    uint8_t uniform;
    uint8_t kind; /* BineShaderValueKind */
    uint8_t reserved;
    uint32_t var;
    uint32_t block;
    uint32_t index;
    uint64_t entry_bits;
} BineShaderValueInfo;

BINE_STATIC_ASSERT(sizeof(BineShaderValueInfo) == 24u, "BineShaderValueInfo must be 24 bytes");

/* Neutral atomic operation kind (replaces string mnemonic parsing in core SPIR-V emitter). */
typedef enum BineShaderAtomicOp {
    BINE_SHADER_ATOMIC_NONE     = 0,
    BINE_SHADER_ATOMIC_ADD      = 1,
    BINE_SHADER_ATOMIC_SUB      = 2,
    BINE_SHADER_ATOMIC_SWAP     = 3,
    BINE_SHADER_ATOMIC_CMP_SWAP = 4,
    BINE_SHADER_ATOMIC_SMIN     = 5,
    BINE_SHADER_ATOMIC_UMIN     = 6,
    BINE_SHADER_ATOMIC_SMAX     = 7,
    BINE_SHADER_ATOMIC_UMAX     = 8,
    BINE_SHADER_ATOMIC_AND      = 9,
    BINE_SHADER_ATOMIC_OR       = 10,
    BINE_SHADER_ATOMIC_XOR      = 11,
    BINE_SHADER_ATOMIC_INC      = 12,
    BINE_SHADER_ATOMIC_DEC      = 13,
    BINE_SHADER_ATOMIC_FMIN     = 14,
    BINE_SHADER_ATOMIC_FMAX     = 15,
    BINE_SHADER_ATOMIC_FADD     = 16
} BineShaderAtomicOp;

/* Neutral image/counter query kind (replaces string mnemonic parsing in core SPIR-V emitter). */
typedef enum BineShaderImageQueryOp {
    BINE_SHADER_IMAGE_QUERY_NONE          = 0,
    BINE_SHADER_IMAGE_QUERY_RESINFO       = 1,
    BINE_SHADER_IMAGE_QUERY_LOD           = 2,
    BINE_SHADER_IMAGE_QUERY_ORDERED_COUNT = 3
} BineShaderImageQueryOp;

typedef struct BineShaderMemInfo {
    uint8_t kind;  /* BineShaderMemKind */
    uint8_t space; /* BineShaderMemSpace */
    uint8_t access;
    uint8_t word;
    uint8_t words;
    uint8_t data_words;
    uint8_t size;
    uint8_t address_arg;
    uint8_t address_words;
    uint8_t exec_arg;
    uint8_t index_arg;
    uint8_t offset_arg;
    uint8_t soffset_arg;
    uint8_t resource_arg;
    uint8_t resource_dwords;
    uint8_t sampler_arg;
    uint8_t sampler_dwords;
    uint8_t data_arg;
    uint8_t ds_offset0;
    uint8_t ds_offset1;
    uint8_t interp_mode;
    uint8_t interp_source;
    uint8_t attr;
    uint8_t chan;
    uint8_t exp_en;
    uint8_t exp_target;
    uint8_t dmask;
    uint8_t atomic_op;      /* BineShaderAtomicOp */
    uint8_t image_query_op; /* BineShaderImageQueryOp */
    uint8_t return_old;          /* non-zero if atomic returns previous value */
    uint8_t resource_slot_plus1; /* 0 = unspecified; (slot + 1) binds BineShaderResourceDesc::slot */
    uint8_t sampler_slot_plus1;  /* 0 = unspecified; (slot + 1) binds sampler ResourceDesc::slot */
    uint16_t ds_offset;
    uint16_t dfmt;
    uint16_t nfmt;
    uint16_t name;
    uint32_t group;
    uint32_t flags;
    uint32_t offset;
    uint32_t image_mods;
    uint32_t platform_flags;
} BineShaderMemInfo;

BINE_STATIC_ASSERT(sizeof(BineShaderMemInfo) == 60u, "BineShaderMemInfo must be 60 bytes");

typedef struct BineShaderInstInfo {
    uint16_t op;  /* BineShaderIrOp */
    uint8_t type; /* BineShaderIrType */
    uint8_t uniform;
    uint32_t flags;
    uint32_t imm;
    uint32_t pc;
    uint32_t result;
    uint32_t arg_begin;
    uint32_t arg_count;
    uint32_t reserved;
} BineShaderInstInfo;

BINE_STATIC_ASSERT(sizeof(BineShaderInstInfo) == 32u, "BineShaderInstInfo must be 32 bytes");

typedef struct BineShaderPhiInfo {
    uint32_t result;
    uint32_t var;
    uint8_t type; /* BineShaderIrType */
    uint8_t uniform;
    uint16_t reserved;
    uint32_t arg_begin;
    uint32_t arg_count;
    uint32_t reserved1;
} BineShaderPhiInfo;

BINE_STATIC_ASSERT(sizeof(BineShaderPhiInfo) == 24u, "BineShaderPhiInfo must be 24 bytes");

typedef struct BineShaderIrBlockInfo {
    uint32_t cfg_block;
    uint32_t order;
    uint32_t begin_pc;
    uint32_t end_pc;
    uint8_t divergent;
    uint8_t cond; /* BineCfgBranchCond */
    uint16_t reserved;
    uint32_t branch_cond;
    uint32_t phi_count;
    uint32_t inst_count;
} BineShaderIrBlockInfo;

BINE_STATIC_ASSERT(sizeof(BineShaderIrBlockInfo) == 32u, "BineShaderIrBlockInfo must be 32 bytes");

typedef struct BineShaderIrUse {
    uint8_t kind; /* 0 = Inst, 1 = Phi */
    uint8_t reserved[3];
    uint32_t block;
    uint32_t index;
    uint32_t arg;
} BineShaderIrUse;

BINE_STATIC_ASSERT(sizeof(BineShaderIrUse) == 16u, "BineShaderIrUse must be 16 bytes");

typedef struct BineShaderIrStats {
    uint64_t machine_instructions;
    uint64_t alu_translated;
    uint64_t alu_unsupported;
    uint64_t memory_nodes;
    uint64_t memory_unsupported;
    uint64_t control_ignored;
    uint64_t other_nodes;
    uint8_t order_fallback;
    uint8_t reserved[7];
} BineShaderIrStats;

BINE_STATIC_ASSERT(sizeof(BineShaderIrStats) == 64u, "BineShaderIrStats must be 64 bytes");

/* Neutral motion plan / upscale hints returned across C99 ABI. */
typedef struct BineShaderMotionPlan {
    uint8_t camera_layout;
    uint8_t has_bone_palette;
    uint8_t has_instance_matrix;
    uint8_t instance_4x4;
    uint8_t has_procedural_vertex_offset;
    uint8_t reserved[3];
    uint32_t camera_slot;
    uint32_t camera_offset;
    uint32_t projection_slot;
    uint32_t projection_offset;
    uint32_t bone_slot;
    uint32_t bone_offset;
    uint32_t bone_stride;
    uint32_t instance_slot;
    uint32_t instance_offset;
    uint32_t instance_stride;
} BineShaderMotionPlan;

BINE_STATIC_ASSERT(sizeof(BineShaderMotionPlan) == 48u, "BineShaderMotionPlan must be 48 bytes");

typedef struct BineShaderUpscaleHints {
    uint8_t vs_role;
    uint8_t ps_class;
    uint8_t screen_sampling;
    uint8_t mrt_color_mask;
    uint8_t mrt_normal_mask;
    uint8_t mrt_depth_vel_mask;
    uint8_t reserved[2];
    uint64_t surface_uv_mask[2];
    uint64_t sampler_surface_mask[2];
} BineShaderUpscaleHints;

BINE_STATIC_ASSERT(sizeof(BineShaderUpscaleHints) == 40u, "BineShaderUpscaleHints must be 40 bytes");

/* Full neutral Core::ResourceBindingDesc & Core::StageInterfaceDesc in C99 POD form. */
typedef struct BineShaderResourceBinding {
    uint32_t slot;
    uint8_t kind; /* BineShaderResourceKind */
    uint8_t numeric_format;
    uint8_t dim;
    uint8_t sample_class;
    uint32_t usage_mask;
    uint32_t vk_format;
    uint32_t num_conversion;
    uint8_t comp_swizzle[4];
    uint8_t storage_format;
    uint8_t arrayed;
    uint8_t cube_coords;
    uint8_t is_srgb;
    uint8_t force_unnormalized;
    uint8_t force_degamma;
    uint8_t apply_scene_mip_bias;
    uint8_t bindless_eligible;
    uint32_t bindless_class;
    uint8_t is_paged;
    uint8_t is_lowered_stage_io;
    uint16_t storage_swizzle;
    uint32_t binding;
    uint32_t descriptor_set;
    uint32_t constant_root;
    uint32_t buffer_ordinal;
    uint32_t table_buffer_index;
    uint32_t buffer_stride;
    uint32_t sampler_edits;
    uint32_t reserved0;
    uint64_t opaque_frontend_key;
} BineShaderResourceBinding;

BINE_STATIC_ASSERT(sizeof(BineShaderResourceBinding) == 80u,
                   "BineShaderResourceBinding must be 80 bytes");

typedef struct BineShaderStageInputAttr {
    uint32_t location;
    uint32_t component_mask;
    uint8_t interp_mode;
    uint8_t interp_loc;
    uint8_t numeric_class;
    uint8_t default_value_kind;
    uint32_t num_conversion;
    uint8_t swizzle[4];
    uint32_t entry_var;
    uint32_t component_entry_vars[4];
    uint8_t is_default;
    uint8_t is_flat;
    uint8_t is_passthrough;
    uint8_t reserved;
    uint32_t reserved1;
} BineShaderStageInputAttr;

BINE_STATIC_ASSERT(sizeof(BineShaderStageInputAttr) == 48u,
                   "BineShaderStageInputAttr must be 48 bytes");

typedef struct BineShaderStageOutputAttr {
    uint32_t location;
    uint32_t component_mask;
    uint8_t numeric_class;
    uint8_t system_value;
    uint8_t system_index;
    uint8_t reserved;
    uint32_t reserved1;
} BineShaderStageOutputAttr;

BINE_STATIC_ASSERT(sizeof(BineShaderStageOutputAttr) == 16u,
                   "BineShaderStageOutputAttr must be 16 bytes");

typedef struct BineShaderSystemValueBinding {
    uint8_t kind;
    uint8_t component;
    uint8_t enabled;
    uint8_t reserved;
    uint32_t entry_var;
} BineShaderSystemValueBinding;

BINE_STATIC_ASSERT(sizeof(BineShaderSystemValueBinding) == 8u,
                   "BineShaderSystemValueBinding must be 8 bytes");

typedef struct BineShaderFloatControls {
    uint8_t denorm_flush32;
    uint8_t denorm_flush16;
    uint8_t denorm_flush64;
    uint8_t denorm_preserve16;
    uint8_t denorm_preserve64;
    uint8_t round_to_zero32;
    uint8_t round_to_zero16;
    uint8_t round_to_zero64;
    uint8_t signed_zero_inf_nan16;
    uint8_t signed_zero_inf_nan32;
    uint8_t signed_zero_inf_nan64;
    uint8_t reserved;
} BineShaderFloatControls;

BINE_STATIC_ASSERT(sizeof(BineShaderFloatControls) == 12u,
                   "BineShaderFloatControls must be 12 bytes");

typedef struct BineShaderBindlessLayout {
    uint8_t enabled;
    uint8_t all_kinds;
    uint8_t reserved[2];
    uint32_t set;
    uint32_t sampler_binding;
    uint32_t sampler_capacity;
    uint32_t push_offset;
    uint32_t sampler_push_offset;
    uint32_t max_stage_images;
    uint32_t max_stage_samplers;
    uint32_t image_count;
    uint32_t sampler_count;
    uint32_t image_bindings[17];
    uint32_t image_capacities[17];
} BineShaderBindlessLayout;

BINE_STATIC_ASSERT(sizeof(BineShaderBindlessLayout) == 176u,
                   "BineShaderBindlessLayout must be 176 bytes");

typedef struct BineShaderTableLayout {
    uint8_t enabled;
    uint8_t draw_id;
    uint8_t reserved[2];
    uint32_t set;
    uint32_t binding;
    uint32_t row_location;
    uint32_t row_dwords;
    uint32_t push_dwords;
    uint32_t entry_dwords;
    uint32_t stage_base_entry;
    uint32_t flat_entry_index;
    uint32_t stage_buffer_cap;
    uint32_t total_buffers;
} BineShaderTableLayout;

BINE_STATIC_ASSERT(sizeof(BineShaderTableLayout) == 44u,
                   "BineShaderTableLayout must be 44 bytes");

typedef struct BineShaderExportSlotDesc {
    uint8_t output;
    uint8_t index;
} BineShaderExportSlotDesc;

BINE_STATIC_ASSERT(sizeof(BineShaderExportSlotDesc) == 2u,
                   "BineShaderExportSlotDesc must be 2 bytes");

typedef struct BineShaderStageInterface {
    uint32_t struct_size;
    uint32_t abi_version;
    uint8_t stage; /* BineShaderStageKind */
    uint8_t tess_primitive;
    uint8_t tess_spacing;
    uint8_t tess_winding;
    uint8_t geom_in_primitive;
    uint8_t geom_out_primitive;
    uint8_t has_position_export_map;
    uint8_t buffer_offset_descending;
    uint8_t user_data_vertex;
    uint8_t buffer_offsets;
    uint8_t barycentrics;
    uint8_t manual_interpolation;
    uint8_t clip_distance_emulation;
    uint8_t dual_source_blending;
    uint8_t front_face_all_bits;
    uint8_t depth_negative_one_to_one;
    uint8_t clip_disabled;
    uint8_t subtract_base_vertex;
    uint8_t subtract_base_instance;
    uint8_t user_clip_plane_mask;
    uint8_t motion_vectors;
    uint8_t scene_jitter; /* 0 disabled, 1 baked address, 2 custom emitter value */
    uint8_t ui_edge_stretch;
    uint8_t dynamic_user_clip_planes; /* optional custom emitter clip-plane words */
    uint32_t subgroup_size;
    uint32_t local_size[3];
    uint32_t shared_memory_bytes;
    uint32_t tess_input_control_points;
    uint32_t tess_output_control_points;
    uint32_t tess_patch_size;
    uint32_t tess_input_attributes;
    uint32_t tess_output_attributes;
    uint32_t geom_output_vertices;
    uint32_t geom_invocations;
    uint32_t export_null_target;
    uint32_t export_pos0_target;
    uint32_t export_first_param_target;
    uint32_t num_color_exports;
    BineShaderExportSlotDesc position_exports[3][4];
    uint32_t color_export_spec_count;
    uint32_t color_swizzle_spec_base;
    uint32_t color_format_spec_base;
    uint32_t color_conv_spec_base;
    uint32_t color_self_scale_spec_base;
    uint32_t stage_binding_slot;
    uint32_t resource_binding_base;
    uint32_t constant_table_binding_base;
    uint32_t buffer_offset_base;
    uint32_t user_data_binding;
    uint32_t user_data_mask;
    uint32_t user_data_reg_count;
    uint32_t mod_push_offset;
    uint32_t mod_param_vectors;
    uint32_t native_width;
    uint32_t native_height;
    uint32_t swizzle_nodes;
    uint32_t tess_constants_slot;
    uint32_t base_vertex_entry_var;
    uint32_t base_instance_entry_var;
    uint32_t max_viewport_width;
    uint32_t max_viewport_height;
    uint32_t user_clip_planes[6][4];
    uint32_t num_samples;
    uint32_t motion_current_location;
    uint32_t motion_previous_location;
    uint32_t motion_output_location;
    uint32_t motion_flag_store;
    uint32_t motion_flag_load;
    uint32_t motion_flag_instance_table;
    uint32_t motion_table_offset;
    uint64_t motion_params_address;
    uint64_t motion_positions_address;
    uint64_t scene_jitter_address;
    uint64_t program_hash;
    BineShaderBindlessLayout bindless;
    BineShaderTableLayout table;
    BineShaderFloatControls float_controls;
    BINE_PTR_FIELD(const BineShaderStageInputAttr *, inputs);
    uint32_t input_count;
    uint32_t output_count;
    BINE_PTR_FIELD(const BineShaderStageOutputAttr *, outputs);
    BINE_PTR_FIELD(const BineShaderSystemValueBinding *, system_inputs);
    uint32_t system_input_count;
    uint32_t reserved1;
    BINE_PTR_FIELD(const char *, program_label_prefix);
    BINE_PTR_FIELD(const char *, stage_tag);
    BINE_PTR_FIELD(const void *, opaque_frontend_stage_data);
} BineShaderStageInterface;

BINE_STATIC_ASSERT(offsetof(BineShaderStageInterface, motion_params_address) % 8u == 0u,
                   "motion_params_address must be 8-byte aligned");
BINE_STATIC_ASSERT(offsetof(BineShaderStageInterface, inputs) % 8u == 0u,
                   "inputs must be 8-byte aligned");
BINE_STATIC_ASSERT(sizeof(BineShaderStageInterface) % 8u == 0u,
                   "BineShaderStageInterface must be 8-byte aligned");

static inline void bine_shader_stage_interface_init(BineShaderStageInterface *iface) {
    if (iface == NULL) {
        return;
    }
    bine_base_zero(iface, sizeof(*iface));
    iface->struct_size = (uint32_t)sizeof(*iface);
    iface->abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
    iface->export_null_target = 9u;
    iface->export_pos0_target = 12u;
    iface->export_first_param_target = 32u;
    iface->num_color_exports = BINE_GPL_MAX_COLOR_ATTACHMENTS;
    iface->user_data_reg_count = 16u;
}

typedef struct BineGplStateCacheKey {
    uint32_t v2_module_version;
    uint32_t reserved;
    uint64_t translator_hash;
    uint64_t ready_flags;
    uint64_t game_scan_fingerprint;
} BineGplStateCacheKey;

BINE_STATIC_ASSERT(sizeof(BineGplStateCacheKey) == 32u,
                   "BineGplStateCacheKey must be 32 bytes");

/* Extended GLSL.std.450 opcode tags accepted by `BineSpvModEmitOpIdFn` alongside `spv::Op`. */
#define BINE_SPV_EXT_ROUND_EVEN             0x10001u
#define BINE_SPV_EXT_FMAX                   0x10002u
#define BINE_SPV_EXT_FCLAMP                 0x10003u
#define BINE_SPV_EXT_PACK_HALF_2X16         0x10004u
#define BINE_SPV_EXT_UNPACK_HALF_2X16       0x10005u
#define BINE_SPV_EXT_PACK_UNORM_2X16        0x10006u
#define BINE_SPV_EXT_UNPACK_UNORM_2X16      0x10007u
#define BINE_SPV_EXT_PACK_SNORM_2X16        0x10008u
#define BINE_SPV_EXT_UNPACK_SNORM_2X16      0x10009u
#define BINE_SPV_EXT_PACK_UNORM_4X8         0x1000Au
#define BINE_SPV_EXT_UNPACK_UNORM_4X8       0x1000Bu
#define BINE_SPV_EXT_PACK_SNORM_4X8         0x1000Cu
#define BINE_SPV_EXT_UNPACK_SNORM_4X8       0x1000Du
#define BINE_SPV_EXT_FIND_I_LSB             0x1000Eu
#define BINE_SPV_EXT_INTERPOLATE_AT_CENTROID 0x1000Fu
#define BINE_SPV_EXT_INTERPOLATE_AT_SAMPLE  0x10010u

/* Sirit / SPIR-V module C99 primitive ops exported by `bine_shader_core`. */
typedef uint32_t (*BineSpvModEmitOpIdFn)(BineShaderSpvModuleHandle mod, uint32_t spv_op,
                                          uint32_t result_type, const uint32_t *words,
                                          uint32_t word_count);
typedef void (*BineSpvModEmitOpVoidFn)(BineShaderSpvModuleHandle mod, uint32_t spv_op,
                                       const uint32_t *words, uint32_t word_count);
typedef uint32_t (*BineSpvModOpFunctionFn)(BineShaderSpvModuleHandle mod, uint32_t result_type,
                                           uint32_t function_control, uint32_t function_type);
typedef void (*BineSpvModOpFunctionEndFn)(BineShaderSpvModuleHandle mod);
typedef uint32_t (*BineSpvModOpFuncParamFn)(BineShaderSpvModuleHandle mod, uint32_t result_type);
typedef uint32_t (*BineSpvModOpLabelFn)(BineShaderSpvModuleHandle mod);
typedef uint32_t (*BineSpvModAddLabelFn)(BineShaderSpvModuleHandle mod, uint32_t label);
typedef uint32_t (*BineSpvModAddVarFn)(BineShaderSpvModuleHandle mod, uint32_t result_type,
                                       uint32_t storage_class, uint32_t initializer);
typedef void (*BineSpvModAddCapabilityFn)(BineShaderSpvModuleHandle mod, uint32_t capability);
typedef uint32_t (*BineSpvModDecorateFn)(BineShaderSpvModuleHandle mod, uint32_t target,
                                         uint32_t decoration, const uint32_t *literals,
                                         uint32_t literal_count);
typedef uint32_t (*BineSpvModMemberDecorateFn)(BineShaderSpvModuleHandle mod, uint32_t struct_type,
                                               uint32_t member, uint32_t decoration,
                                               const uint32_t *literals, uint32_t literal_count);
typedef uint32_t (*BineSpvModNameFn)(BineShaderSpvModuleHandle mod, uint32_t target,
                                     const char *name);
typedef uint32_t (*BineSpvModTypeStructFn)(BineShaderSpvModuleHandle mod, const uint32_t *members,
                                           uint32_t member_count);
typedef uint32_t (*BineSpvModTypeArrayFn)(BineShaderSpvModuleHandle mod, uint32_t element_type,
                                          uint32_t length);
typedef uint32_t (*BineSpvModTypeRuntimeArrayFn)(BineShaderSpvModuleHandle mod,
                                                 uint32_t element_type);
typedef uint32_t (*BineSpvModTypeFunctionFn)(BineShaderSpvModuleHandle mod, uint32_t return_type,
                                             const uint32_t *args, uint32_t arg_count);
typedef uint32_t (*BineSpvModTypeSamplerFn)(BineShaderSpvModuleHandle mod);
typedef uint32_t (*BineSpvModConstCompFn)(BineShaderSpvModuleHandle mod, uint32_t result_type,
                                          const uint32_t *constituents, uint32_t count);

typedef struct BineSpirvModuleOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineSpvModEmitOpIdFn, emit_op_id);
    BINE_PTR_FIELD(BineSpvModEmitOpVoidFn, emit_op_void);
    BINE_PTR_FIELD(BineSpvModOpFunctionFn, op_function);
    BINE_PTR_FIELD(BineSpvModOpFunctionEndFn, op_function_end);
    BINE_PTR_FIELD(BineSpvModOpFuncParamFn, op_function_parameter);
    BINE_PTR_FIELD(BineSpvModOpLabelFn, op_label);
    BINE_PTR_FIELD(BineSpvModAddLabelFn, add_label);
    BINE_PTR_FIELD(BineSpvModAddVarFn, add_global_variable);
    BINE_PTR_FIELD(BineSpvModAddVarFn, add_local_variable);
    BINE_PTR_FIELD(BineSpvModAddCapabilityFn, add_capability);
    BINE_PTR_FIELD(BineSpvModDecorateFn, decorate);
    BINE_PTR_FIELD(BineSpvModMemberDecorateFn, member_decorate);
    BINE_PTR_FIELD(BineSpvModNameFn, name);
    BINE_PTR_FIELD(BineSpvModTypeStructFn, type_struct);
    BINE_PTR_FIELD(BineSpvModTypeArrayFn, type_array);
    BINE_PTR_FIELD(BineSpvModTypeRuntimeArrayFn, type_runtime_array);
    BINE_PTR_FIELD(BineSpvModTypeFunctionFn, type_function);
    BINE_PTR_FIELD(BineSpvModTypeSamplerFn, type_sampler);
    BINE_PTR_FIELD(BineSpvModConstCompFn, constant_composite);
} BineSpirvModuleOps;

BINE_STATIC_ASSERT(sizeof(BineSpirvModuleOps) == 160u,
                   "BineSpirvModuleOps must be 160 bytes");

/* Spirv::Builder C99 primitive ops exported by `bine_shader_core`. */
typedef BineShaderSpvModuleHandle (*BineSpvBGetModuleFn)(BineShaderSpvBuilderHandle b);
typedef uint32_t (*BineSpvBGetU32Fn)(BineShaderSpvBuilderHandle b);
typedef void (*BineSpvBVoidU32Fn)(BineShaderSpvBuilderHandle b, uint32_t arg);
typedef int (*BineSpvBQueryU32Fn)(BineShaderSpvBuilderHandle b);
typedef int (*BineSpvBFailFn)(BineShaderSpvBuilderHandle b, const char *reason, const char *detail);
typedef void (*BineSpvBSetBlockExitFn)(BineShaderSpvBuilderHandle b, uint32_t ir_block, uint32_t label);
typedef uint64_t (*BineSpvBGetU64Fn)(BineShaderSpvBuilderHandle b);
typedef uint32_t (*BineSpvBU32ToU32Fn)(BineShaderSpvBuilderHandle b, uint32_t arg);
typedef uint32_t (*BineSpvBU32PairToU32Fn)(BineShaderSpvBuilderHandle b, uint32_t a, uint32_t c);
typedef uint32_t (*BineSpvBConstIntFn)(BineShaderSpvBuilderHandle b, uint32_t spv_type, uint64_t bits);
typedef uint32_t (*BineSpvBConstU64Fn)(BineShaderSpvBuilderHandle b, uint64_t val);
typedef uint32_t (*BineSpvBConstBoolFn)(BineShaderSpvBuilderHandle b, int val);
typedef uint32_t (*BineSpvBConstF32Fn)(BineShaderSpvBuilderHandle b, float val);
typedef int (*BineSpvBWordConstFn)(BineShaderSpvBuilderHandle b, uint32_t val, uint32_t *out_bits);
typedef int (*BineSpvBConstOfFn)(BineShaderSpvBuilderHandle b, uint32_t val, uint64_t *out_bits,
                                 uint32_t *out_width);
typedef void (*BineSpvBSetValueFn)(BineShaderSpvBuilderHandle b, uint32_t id, uint32_t spv,
                                   uint32_t type);
typedef int (*BineSpvBPredU32Fn)(BineShaderSpvBuilderHandle b, uint32_t id);
typedef uint32_t (*BineSpvBMemResultsFn)(BineShaderSpvBuilderHandle b, uint32_t mem_index,
                                         uint32_t *out_ids, uint32_t cap);
typedef int (*BineSpvBEmitScalarLoadFn)(BineShaderSpvBuilderHandle b,
                                        const BineShaderInstInfo *inst,
                                        const BineShaderMemInfo *mem);
typedef uint32_t (*BineSpvBLoadWordFn)(BineShaderSpvBuilderHandle b,
                                        const BineShaderInstInfo *inst,
                                        const BineShaderMemInfo *mem, uint32_t byte_address);
typedef uint32_t (*BineSpvBMemQueryFn)(BineShaderSpvBuilderHandle b,
                                        const BineShaderInstInfo *inst,
                                        const BineShaderMemInfo *mem);
typedef uint32_t (*BineSpvBInstQueryFn)(BineShaderSpvBuilderHandle b,
                                         const BineShaderInstInfo *inst);
typedef uint32_t (*BineSpvBLoadSubFn)(BineShaderSpvBuilderHandle b,
                                       const BineShaderInstInfo *inst,
                                       const BineShaderMemInfo *mem, uint32_t byte_address,
                                       uint32_t bytes);
typedef int (*BineSpvBStoreBufFn)(BineShaderSpvBuilderHandle b, const BineShaderInstInfo *inst,
                                  const BineShaderMemInfo *mem, uint32_t byte_address,
                                  uint32_t val);
typedef int (*BineSpvBStoreSubFn)(BineShaderSpvBuilderHandle b, const BineShaderInstInfo *inst,
                                  const BineShaderMemInfo *mem, uint32_t byte_address,
                                  uint32_t bytes, uint32_t val);
typedef int (*BineSpvBBeginExecGuardFn)(BineShaderSpvBuilderHandle b,
                                        const BineShaderInstInfo *inst,
                                        const BineShaderMemInfo *mem, uint32_t *out_merge,
                                        uint32_t *out_body, uint32_t *out_from);
typedef int (*BineSpvBBeginStoreGuardFn)(BineShaderSpvBuilderHandle b,
                                         const BineShaderInstInfo *inst,
                                         const BineShaderMemInfo *mem, uint32_t extra_cond,
                                         uint32_t *out_merge, uint32_t *out_body,
                                         uint32_t *out_from);
typedef uint32_t (*BineSpvBEndExecGuardValFn)(BineShaderSpvBuilderHandle b, uint32_t merge,
                                              uint32_t body, uint32_t from, uint32_t val);
typedef uint32_t (*BineSpvBTessPatchVarFn)(BineShaderSpvBuilderHandle b, uint32_t attr, int output);
typedef uint32_t (*BineSpvBGeomInputFn)(BineShaderSpvBuilderHandle b, uint32_t loc, uint32_t vtx,
                                        uint32_t comp);
typedef void (*BineSpvBWriteCompFn)(BineShaderSpvBuilderHandle b, uint32_t var, uint32_t comp,
                                     uint32_t val);
typedef void (*BineSpvBWriteScalarFn)(BineShaderSpvBuilderHandle b, uint32_t var, uint32_t val);

typedef struct BineSpirvBuilderOps {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineSpvBGetModuleFn, get_module);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, current_label);
    BINE_PTR_FIELD(BineSpvBVoidU32Fn, add_label);
    BINE_PTR_FIELD(BineSpvBVoidU32Fn, add_interface);
    BINE_PTR_FIELD(BineSpvBFailFn, fail);
    BINE_PTR_FIELD(BineSpvBQueryU32Fn, has_failed);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, current_block);
    BINE_PTR_FIELD(BineSpvBSetBlockExitFn, set_block_exit_label);
    BINE_PTR_FIELD(BineSpvBVoidU32Fn, set_entry_label);
    BINE_PTR_FIELD(BineSpvBGetU64Fn, label_epoch);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, push_data_var);
    BINE_PTR_FIELD(BineSpvBVoidU32Fn, set_push_data_var);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, basic_type);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, vec_type);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, ptr_type);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, type_of);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, undef);
    BINE_PTR_FIELD(BineSpvBConstIntFn, const_int);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, const_u32);
    BINE_PTR_FIELD(BineSpvBConstU64Fn, const_u64);
    BINE_PTR_FIELD(BineSpvBConstBoolFn, const_bool);
    BINE_PTR_FIELD(BineSpvBConstF32Fn, const_f32);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, add_u32);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, mul_u32);
    BINE_PTR_FIELD(BineSpvBWordConstFn, word_constant);
    BINE_PTR_FIELD(BineSpvBConstOfFn, constant_of);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, as);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, note_type);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, spv_type_of);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, as_u32);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, as_i32);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, as_u64);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, as_f32);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, bool_to_u32);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, u32_to_bool);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, value);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, value_or_undef);
    BINE_PTR_FIELD(BineSpvBSetValueFn, set_value);
    BINE_PTR_FIELD(BineSpvBPredU32Fn, value_ready);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, cached_value);
    BINE_PTR_FIELD(BineSpvBPredU32Fn, entry_reaches_live_inst);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, mem_slot);
    BINE_PTR_FIELD(BineSpvBMemResultsFn, mem_results);
    BINE_PTR_FIELD(BineSpvBEmitScalarLoadFn, emit_scalar_load);
    BINE_PTR_FIELD(BineSpvBLoadWordFn, load_word);
    BINE_PTR_FIELD(BineSpvBMemQueryFn, buffer_address);
    BINE_PTR_FIELD(BineSpvBInstQueryFn, node_buffer_offset);
    BINE_PTR_FIELD(BineSpvBLoadSubFn, load_sub_dword);
    BINE_PTR_FIELD(BineSpvBStoreBufFn, store_buffer_dword);
    BINE_PTR_FIELD(BineSpvBStoreSubFn, store_sub_dword);
    BINE_PTR_FIELD(BineSpvBBeginExecGuardFn, begin_exec_guard);
    BINE_PTR_FIELD(BineSpvBBeginStoreGuardFn, begin_store_guard);
    BINE_PTR_FIELD(BineSpvBVoidU32Fn, end_exec_guard);
    BINE_PTR_FIELD(BineSpvBEndExecGuardValFn, end_exec_guard_value);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, read_component_conversion);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, write_component_conversion);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, ufloat_to_f32);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, f32_to_ufloat);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, buffer_struct);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, buffer_var);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, constant_var);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, fallback_image);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, fallback_sampler);
    BINE_PTR_FIELD(BineSpvBMemQueryFn, descriptor_root);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, user_data_word);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, bindless_image_array);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, bindless_sampler_array);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, resource_image_type);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, vertex_builtin);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, fragment_builtin);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, frag_coord_component);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, compute_builtin);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, position_output);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, vertex_output);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, vertex_attribute_component);
    BINE_PTR_FIELD(BineSpvBWriteCompFn, write_component);
    BINE_PTR_FIELD(BineSpvBWriteScalarFn, write_scalar);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, tess_coord_var);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, tess_primitive_id_var);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, tess_invocation_id_var);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, tess_input_var);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, tess_output_var);
    BINE_PTR_FIELD(BineSpvBTessPatchVarFn, tess_patch_var);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, tess_level_outer_var);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, tess_level_inner_var);
    BINE_PTR_FIELD(BineSpvBGeomInputFn, geometry_input_component);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, geometry_position);
    BINE_PTR_FIELD(BineSpvBQueryU32Fn, split_compute_wave);
    BINE_PTR_FIELD(BineSpvBGetU32Fn, subgroup_lane);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, ballot_mask);
    BINE_PTR_FIELD(BineSpvBU32PairToU32Fn, wave_shuffle);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, wave_ballot);
    BINE_PTR_FIELD(BineSpvBU32ToU32Fn, lane_bit);
} BineSpirvBuilderOps;

BINE_STATIC_ASSERT(sizeof(BineSpirvBuilderOps) == 752u,
                   "BineSpirvBuilderOps must be 752 bytes");

/* Frontend custom memory/stage emitter vtable invoked by `bine_shader_core` during SPIR-V emit. */
typedef int (*BineCeBuilderPredFn)(void *ctx, BineShaderSpvBuilderHandle b);
typedef int (*BineCeConstFlagFn)(const void *ctx);
typedef void (*BineCeBuilderVoidFn)(void *ctx, BineShaderSpvBuilderHandle b);
typedef int (*BineCeIsLoweredFn)(const void *ctx, BineShaderSpvBuilderHandle b,
                                 const BineShaderInstInfo *inst, const BineShaderMemInfo *mem);
typedef int (*BineCeCheckMemFn)(void *ctx, BineShaderSpvBuilderHandle b,
                                const BineShaderInstInfo *inst, const BineShaderMemInfo *mem,
                                int *out_handled);
typedef int (*BineCeMatEntryVarFn)(void *ctx, BineShaderSpvBuilderHandle b, uint32_t entry_id,
                                   uint32_t var, uint32_t ir_type, uint32_t *out_id);
typedef int (*BineCeEmitLazyFn)(void *ctx, BineShaderSpvBuilderHandle b, uint32_t value_id);
typedef int (*BineCeBufStrideFn)(void *ctx, BineShaderSpvBuilderHandle b,
                                 const BineShaderInstInfo *inst, const BineShaderMemInfo *mem,
                                 uint32_t slot, uint32_t *out_id);
typedef int (*BineCeDsCounterFn)(void *ctx, BineShaderSpvBuilderHandle b,
                                 const BineShaderInstInfo *inst, const BineShaderMemInfo *mem,
                                 int append, int *out_handled);
typedef int (*BineCeLoadImageFn)(void *ctx, BineShaderSpvBuilderHandle b,
                                 const BineShaderInstInfo *inst, const BineShaderMemInfo *mem,
                                 uint32_t slot, uint32_t image_type, uint32_t *out_id);
typedef int (*BineCeLoadSamplerFn)(void *ctx, BineShaderSpvBuilderHandle b,
                                   const BineShaderInstInfo *inst, const BineShaderMemInfo *mem,
                                   uint32_t slot, uint32_t *out_id);
typedef int (*BineCeNonUniformFn)(const void *ctx, BineShaderSpvBuilderHandle b,
                                  const BineShaderInstInfo *inst, const BineShaderMemInfo *mem);
typedef int (*BineCeOutIdFn)(void *ctx, BineShaderSpvBuilderHandle b, uint32_t *out_id);
typedef int (*BineCeU32OutIdFn)(void *ctx, BineShaderSpvBuilderHandle b, uint32_t idx,
                                uint32_t *out_id);
typedef int (*BineCeExportFn)(void *ctx, BineShaderSpvBuilderHandle b, uint32_t block_idx,
                              const BineShaderInstInfo *inst, const BineShaderMemInfo *mem,
                              int *out_handled);
typedef int (*BineCeLoadWordFn)(void *ctx, BineShaderSpvBuilderHandle b,
                                const BineShaderInstInfo *inst, const BineShaderMemInfo *mem,
                                uint32_t slot, uint32_t byte_address, uint32_t *out_id);
typedef int (*BineCePagedStoreFn)(void *ctx, BineShaderSpvBuilderHandle b, uint32_t slot,
                                  uint32_t byte_address, uint32_t val, int *out_handled);

typedef struct BineSpirvCustomEmitterVtable {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(BineCeBuilderPredFn, check_preconditions);
    BINE_PTR_FIELD(BineCeConstFlagFn, requires_physical_storage_buffer);
    BINE_PTR_FIELD(BineCeConstFlagFn, requires_inline_loop_control);
    BINE_PTR_FIELD(BineCeBuilderPredFn, check_program_supported);
    BINE_PTR_FIELD(BineCeBuilderVoidFn, prepare_module);
    BINE_PTR_FIELD(BineCeBuilderVoidFn, declare_functions);
    BINE_PTR_FIELD(BineCeBuilderVoidFn, declare_entry_locals);
    BINE_PTR_FIELD(BineCeBuilderVoidFn, emit_entry_prologue);
    BINE_PTR_FIELD(BineCeBuilderPredFn, emit_stage_prologue);
    BINE_PTR_FIELD(BineCeBuilderVoidFn, emit_execution_modes);
    BINE_PTR_FIELD(BineCeIsLoweredFn, is_lowered_stage_inst);
    BINE_PTR_FIELD(BineCeCheckMemFn, check_memory_supported);
    BINE_PTR_FIELD(BineCeMatEntryVarFn, try_materialize_entry_var);
    BINE_PTR_FIELD(BineCeEmitLazyFn, try_emit_lazy_value);
    BINE_PTR_FIELD(BineCeCheckMemFn, try_emit_scalar_load);
    BINE_PTR_FIELD(BineCeCheckMemFn, try_emit_buffer_load);
    BINE_PTR_FIELD(BineCeCheckMemFn, try_emit_buffer_store);
    BINE_PTR_FIELD(BineCeBufStrideFn, try_emit_buffer_stride);
    BINE_PTR_FIELD(BineCeCheckMemFn, try_emit_shared);
    BINE_PTR_FIELD(BineCeDsCounterFn, try_emit_data_share_counter);
    BINE_PTR_FIELD(BineCeLoadImageFn, try_load_image);
    BINE_PTR_FIELD(BineCeLoadSamplerFn, try_load_sampler);
    BINE_PTR_FIELD(BineCeNonUniformFn, requires_non_uniform_sampled_image);
    BINE_PTR_FIELD(BineCeOutIdFn, try_read_motion_param);
    BINE_PTR_FIELD(BineCeU32OutIdFn, try_read_flat_user_data);
    BINE_PTR_FIELD(BineCeU32OutIdFn, try_read_push_word);
    BINE_PTR_FIELD(BineCeOutIdFn, try_get_custom_push_block);
    BINE_PTR_FIELD(BineCeExportFn, try_emit_export);
    BINE_PTR_FIELD(BineCeCheckMemFn, try_emit_image_atomic);
    BINE_PTR_FIELD(BineCeU32OutIdFn, try_emit_user_data_word);
    BINE_PTR_FIELD(BineCeU32OutIdFn, try_emit_flat_word);
    BINE_PTR_FIELD(BineCeLoadWordFn, try_load_word);
    BINE_PTR_FIELD(BineCePagedStoreFn, try_emit_paged_buffer_store);
    /* Optional ABI v1 tail, present when struct_size covers this member. */
    BINE_PTR_FIELD(BineCeU32OutIdFn, try_read_clip_plane_word);
    BINE_PTR_FIELD(BineCeOutIdFn, try_read_scene_jitter);
} BineSpirvCustomEmitterVtable;

BINE_STATIC_ASSERT(offsetof(BineSpirvCustomEmitterVtable, try_read_clip_plane_word) == 272u,
                   "BineSpirvCustomEmitterVtable ABI v1 prefix must be 272 bytes");

typedef struct BineSpirvEmitOptions {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t subgroup_size;
    uint32_t spirv_magic;
    uint8_t allow_image_mods;
    uint8_t buffer_offsets;
    uint8_t vs_role;
    uint8_t has_upscale;
    uint32_t reserved0;
    BineShaderUpscaleHints upscale;
    BINE_PTR_FIELD(const void *, opaque_injection);
    BINE_PTR_FIELD(const BineSpirvCustomEmitterVtable *, custom_vtable);
    BINE_PTR_FIELD(void *, custom_ctx);
} BineSpirvEmitOptions;

BINE_STATIC_ASSERT(sizeof(BineSpirvEmitOptions) == 88u,
                   "BineSpirvEmitOptions must be 88 bytes");

typedef void (*BineSpvWordsSinkFn)(void *ctx, const uint32_t *words, uint32_t word_count);
typedef void (*BineStrSinkFn)(void *ctx, const char *text, uint32_t len);

/* BineShaderCoreApi function pointer typedefs. */
typedef int (*BineCoreBoolQueryFn)(void);
typedef BineShaderCfgHandle (*BineCfgCreateFn)(void);
typedef BineShaderCfgHandle (*BineCfgCloneFn)(const BineShaderCfgOpaque *src);
typedef void (*BineCfgDestroyFn)(BineShaderCfgHandle cfg);
typedef int (*BineCfgBuildFn)(BineShaderCfgHandle cfg, const BineCfgFlowInst *insts, uint32_t count,
                              char *err_buf, uint32_t err_cap, uint32_t *out_err_pc);
typedef void (*BineCfgAnalyzeExecFn)(BineShaderCfgHandle cfg, const BineCfgFlowInst *insts,
                                     uint32_t count);
typedef int (*BineCfgPassFn)(BineShaderCfgHandle cfg, char *err_buf, uint32_t err_cap);
typedef void (*BineCfgLiftExecFn)(BineShaderCfgHandle cfg, const BineCfgFlowInst *insts,
                                  uint32_t count, const BineShaderRegisterModel *reg_model,
                                  int lift_ifs, int lift_loops, BineCfgExecLiftStats *out_stats);
typedef uint32_t (*BineCfgCountFn)(const BineShaderCfgOpaque *cfg);
typedef int (*BineCfgBlockInfoFn)(const BineShaderCfgOpaque *cfg, uint32_t block,
                                  BineCfgBlockInfo *out_info);
typedef uint32_t (*BineCfgBlockSuccsFn)(const BineShaderCfgOpaque *cfg, uint32_t block,
                                        BineCfgEdge *out_edges, uint32_t cap);
typedef uint32_t (*BineCfgBlockPredsFn)(const BineShaderCfgOpaque *cfg, uint32_t block,
                                        uint32_t *out_preds, uint32_t cap);
typedef uint32_t (*BineCfgIdxToPcFn)(const BineShaderCfgOpaque *cfg, uint32_t inst_index);
typedef int (*BineCfgDomInfoFn)(const BineShaderCfgOpaque *cfg, uint32_t block, uint32_t *out_idom,
                                uint8_t *out_reachable);
typedef int (*BineCfgDominatesFn)(const BineShaderCfgOpaque *cfg, uint32_t a, uint32_t b);
typedef void (*BineCfgTreeSummaryFn)(const BineShaderCfgOpaque *cfg,
                                     BineCfgTreeSummary *out_summary);
typedef int (*BineCfgExecLiftQueryFn)(const BineShaderCfgOpaque *cfg, uint32_t cfg_block,
                                      uint32_t inst_idx, int *out_is_branch, int *out_skip,
                                      int *out_demote, int *out_lifted_loop_hdr);
typedef BineShaderIrHandle (*BineIrCreateFn)(const BineShaderRegisterModel *reg_model);
typedef BineShaderIrHandle (*BineIrCloneFn)(const BineShaderIrOpaque *src);
typedef void (*BineIrDestroyFn)(BineShaderIrHandle ir);
typedef int (*BineIrPrepareBlocksFn)(BineShaderIrHandle ir, BineShaderCfgHandle cfg,
                                     uint32_t *out_cfg_blocks, uint32_t cap, char *err_buf,
                                     uint32_t err_cap);
typedef void (*BineIrInsertPhisFn)(BineShaderIrHandle ir, const BineShaderCfgOpaque *cfg,
                                   const uint32_t *def_counts, const uint32_t *def_blocks_flat);
typedef void (*BineIrFrontierFn)(BineShaderIrHandle ir, const BineShaderCfgOpaque *cfg,
                                 uint32_t var, uint32_t *out_frontier, uint32_t *inout_count);
typedef uint32_t (*BineIrAddValueFn)(BineShaderIrHandle ir, uint32_t type, uint8_t uniform,
                                     uint8_t kind, uint32_t var, uint64_t entry_bits);
typedef uint32_t (*BineIrUndefFn)(BineShaderIrHandle ir, uint32_t type, uint8_t uniform);
typedef int (*BineIrGetValueFn)(const BineShaderIrOpaque *ir, uint32_t val_id,
                                BineShaderValueInfo *out_info);
typedef int (*BineIrSetValueVarFn)(BineShaderIrHandle ir, uint32_t val_id, uint32_t var);
typedef uint32_t (*BineIrCountFn)(const BineShaderIrOpaque *ir);
typedef uint32_t (*BineIrAddInstFn)(BineShaderIrHandle ir, uint32_t ir_block, uint16_t op,
                                    uint8_t type, uint8_t uniform, const uint32_t *args,
                                    uint32_t arg_count, uint32_t imm, uint32_t flags, uint32_t pc);
typedef void (*BineIrAddVoidFn)(BineShaderIrHandle ir, uint32_t ir_block, uint16_t op,
                                const uint32_t *args, uint32_t arg_count, uint32_t imm,
                                uint32_t flags, uint32_t pc);
typedef uint32_t (*BineIrAddOpaqueFn)(BineShaderIrHandle ir, uint32_t ir_block, const char *name,
                                      uint8_t type, uint8_t uniform, const uint32_t *args,
                                      uint32_t arg_count, uint32_t pc);
typedef uint32_t (*BineIrAddMemFn)(BineShaderIrHandle ir, const BineShaderMemInfo *mem,
                                   const char *mnemonic);
typedef void (*BineIrAddUnsupFn)(BineShaderIrHandle ir, const char *reason);
typedef void (*BineIrStatsModFn)(BineShaderIrHandle ir, const BineShaderIrStats *delta);
typedef void (*BineIrStatsGetFn)(const BineShaderIrOpaque *ir, BineShaderIrStats *out_stats);
typedef uint32_t (*BineIrCastInBlockFn)(BineShaderIrHandle ir, uint32_t ir_block, uint32_t val,
                                        uint8_t want_type, uint32_t pc);
typedef uint32_t (*BineIrExtInBlockFn)(BineShaderIrHandle ir, uint32_t ir_block, uint32_t val,
                                       uint8_t want_type, int is_signed, uint32_t pc);
typedef void (*BineIrSetBranchCondFn)(BineShaderIrHandle ir, uint32_t ir_block,
                                      uint32_t branch_cond);
typedef int (*BineIrGetBlockFn)(const BineShaderIrOpaque *ir, uint32_t ir_block,
                                BineShaderIrBlockInfo *out_info);
typedef uint32_t (*BineIrBlockOfCfgFn)(const BineShaderIrOpaque *ir, uint32_t cfg_block);
typedef int (*BineIrGetInstFn)(const BineShaderIrOpaque *ir, uint32_t ir_block, uint32_t inst_idx,
                               BineShaderInstInfo *out_inst);
typedef uint32_t (*BineIrReadArgsFn)(const BineShaderIrOpaque *ir, uint32_t begin_idx,
                                     uint32_t count, uint32_t *out_args, uint32_t cap);
typedef int (*BineIrGetPhiFn)(const BineShaderIrOpaque *ir, uint32_t ir_block, uint32_t phi_idx,
                              BineShaderPhiInfo *out_phi);
typedef int (*BineIrSetPhiInAtFn)(BineShaderIrHandle ir, uint32_t ir_block, uint32_t phi_idx,
                                  uint32_t cfg_pred_slot, uint32_t value_id);
typedef int (*BineIrGetMemFn)(const BineShaderIrOpaque *ir, uint32_t mem_idx,
                              BineShaderMemInfo *out_mem);
typedef const char *(*BineIrMemNameFn)(const BineShaderIrOpaque *ir, uint16_t name_idx);
typedef uint32_t (*BineIrMutPassFn)(BineShaderIrHandle ir);
typedef void (*BineIrDumpFn)(const BineShaderIrOpaque *ir, BineStrSinkFn sink, void *sink_ctx);
typedef uint32_t (*BineIrBlockSuccsFn)(const BineShaderIrOpaque *ir, uint32_t ir_block,
                                       uint32_t *out_cfg_targets, uint32_t cap);
typedef BineShaderIrUsesHandle (*BineIrUsesBuildFn)(const BineShaderIrOpaque *ir);
typedef void (*BineIrUsesDestroyFn)(BineShaderIrUsesHandle uses);
typedef uint32_t (*BineIrUsesForValFn)(const BineShaderIrUsesOpaque *uses, uint32_t val_id,
                                       BineShaderIrUse *out_uses, uint32_t cap);
typedef uint32_t (*BineIrUsesCountFn)(const BineShaderIrUsesOpaque *uses, uint32_t val_id);
typedef void (*BineAnalyzeMotionFn)(const BineShaderIrOpaque *ir,
                                    const BineShaderResourceBinding *res, uint32_t res_count,
                                    const uint32_t *node_slots, uint32_t node_slot_count,
                                    uint32_t pos0_export_target, BineShaderMotionPlan *out_plan);
typedef void (*BineAnalyzeUpscaleFn)(const BineShaderIrOpaque *ir,
                                     const BineShaderResourceBinding *res, uint32_t res_count,
                                     const uint32_t *node_slots, uint32_t node_slot_count,
                                     const uint32_t *node_sampler_slots,
                                     uint32_t node_sampler_count,
                                     const BineShaderStageInterface *stage_iface,
                                     BineShaderUpscaleHints *out_hints);
typedef int (*BineSpvEmitFn)(const BineShaderIrOpaque *ir, const BineShaderCfgOpaque *cfg,
                             const BineShaderResourceBinding *res, uint32_t res_count,
                             const uint32_t *node_slots, uint32_t node_slot_count,
                             const uint32_t *node_sampler_slots, uint32_t node_sampler_count,
                             const BineShaderStageInterface *stage_iface,
                             const BineSpirvEmitOptions *options, BineSpvWordsSinkFn spirv_sink,
                             void *spirv_ctx, char *err_reason, uint32_t err_reason_cap,
                             char *err_detail, uint32_t err_detail_cap, int *out_uses_flat_ud);
typedef void (*BineSpvEmitAuxTessFn)(uint8_t aux_kind, const uint32_t *param_locs, uint32_t count,
                                     BineSpvWordsSinkFn spirv_sink, void *spirv_ctx);
typedef void (*BineSpvEmitDiscardFn)(const uint8_t *locations, const uint8_t *components,
                                     uint32_t count, BineSpvWordsSinkFn spirv_sink,
                                     void *spirv_ctx);
typedef int (*BineAnalyzeWave64Fn)(const BineShaderIrOpaque *ir, uint8_t stage,
                                   uint32_t flags, uint32_t swizzle_nodes,
                                   uint32_t gds_uses, uint32_t shared_uses,
                                   uint32_t export_nodes);

/* Flags for `BineAnalyzeWave64Fn`. */
enum BineWavePlanFlags {
    BINE_WAVE_PLAN_ALLOW_LOCAL_MASKS = 1u << 0,
    BINE_WAVE_PLAN_SELECTIVE_FRAG_FLOOR = 1u << 1,
    BINE_WAVE_PLAN_TESS_LDS_SAFE = 1u << 2
};

/* Complete C99 API exposed by `bine_shader_core` (`bine_shader_core_get_api`). */
typedef struct BineShaderCoreApi {
    uint32_t struct_size;
    uint32_t abi_version;

    /* Host shader policy callbacks (from `GcnV2::GetShaderHostCallbacks`). */
    BINE_PTR_FIELD(BineCoreBoolQueryFn, host_defer_lane_select);
    BINE_PTR_FIELD(BineCoreBoolQueryFn, host_lane_regions);
    BINE_PTR_FIELD(BineCoreBoolQueryFn, host_access_words);
    BINE_PTR_FIELD(BineCoreBoolQueryFn, host_export_f16_direct);
    BINE_PTR_FIELD(BineCoreBoolQueryFn, host_allow_image_mods);
    BINE_PTR_FIELD(BineCoreBoolQueryFn, host_defer_stats);

    /* CFG lifecycle & passes. */
    BINE_PTR_FIELD(BineCfgCreateFn, cfg_create);
    BINE_PTR_FIELD(BineCfgCloneFn, cfg_clone);
    BINE_PTR_FIELD(BineCfgDestroyFn, cfg_destroy);
    BINE_PTR_FIELD(BineCfgBuildFn, cfg_build);
    BINE_PTR_FIELD(BineCfgAnalyzeExecFn, cfg_analyze_exec);
    BINE_PTR_FIELD(BineCfgPassFn, cfg_compute_dominators);
    BINE_PTR_FIELD(BineCfgPassFn, cfg_find_loops);
    BINE_PTR_FIELD(BineCfgPassFn, cfg_structure);
    BINE_PTR_FIELD(BineCfgLiftExecFn, cfg_lift_exec);
    BINE_PTR_FIELD(BineCfgCountFn, cfg_block_count);
    BINE_PTR_FIELD(BineCfgCountFn, cfg_entry);
    BINE_PTR_FIELD(BineCfgBlockInfoFn, cfg_block_info);
    BINE_PTR_FIELD(BineCfgBlockSuccsFn, cfg_block_succs);
    BINE_PTR_FIELD(BineCfgBlockPredsFn, cfg_block_preds);
    BINE_PTR_FIELD(BineCfgIdxToPcFn, cfg_index_to_pc);
    BINE_PTR_FIELD(BineCfgDomInfoFn, cfg_dom_info);
    BINE_PTR_FIELD(BineCfgDominatesFn, cfg_dominates);
    BINE_PTR_FIELD(BineCfgTreeSummaryFn, cfg_tree_summary);
    BINE_PTR_FIELD(BineCfgExecLiftQueryFn, cfg_exec_lift_query);

    /* IR program lifecycle, construction & queries. */
    BINE_PTR_FIELD(BineIrCreateFn, ir_create);
    BINE_PTR_FIELD(BineIrCloneFn, ir_clone);
    BINE_PTR_FIELD(BineIrDestroyFn, ir_destroy);
    BINE_PTR_FIELD(BineIrPrepareBlocksFn, ir_prepare_blocks);
    BINE_PTR_FIELD(BineIrInsertPhisFn, ir_insert_phis);
    BINE_PTR_FIELD(BineIrFrontierFn, ir_compute_dom_frontier_for_defs);
    BINE_PTR_FIELD(BineIrAddValueFn, ir_add_value);
    BINE_PTR_FIELD(BineIrUndefFn, ir_undef);
    BINE_PTR_FIELD(BineIrGetValueFn, ir_get_value);
    BINE_PTR_FIELD(BineIrSetValueVarFn, ir_set_value_var);
    BINE_PTR_FIELD(BineIrCountFn, ir_value_count);
    BINE_PTR_FIELD(BineIrAddInstFn, ir_add_inst);
    BINE_PTR_FIELD(BineIrAddVoidFn, ir_add_void);
    BINE_PTR_FIELD(BineIrAddOpaqueFn, ir_add_opaque);
    BINE_PTR_FIELD(BineIrAddMemFn, ir_add_mem);
    BINE_PTR_FIELD(BineIrAddUnsupFn, ir_add_unsupported);
    BINE_PTR_FIELD(BineIrStatsModFn, ir_add_stats);
    BINE_PTR_FIELD(BineIrStatsGetFn, ir_get_stats);
    BINE_PTR_FIELD(BineIrCastInBlockFn, ir_bitcast_in_block);
    BINE_PTR_FIELD(BineIrExtInBlockFn, ir_extend_in_block);
    BINE_PTR_FIELD(BineIrCastInBlockFn, ir_ensure_in_block);
    BINE_PTR_FIELD(BineIrSetBranchCondFn, ir_set_block_branch_cond);
    BINE_PTR_FIELD(BineIrCountFn, ir_block_count);
    BINE_PTR_FIELD(BineIrGetBlockFn, ir_get_block);
    BINE_PTR_FIELD(BineIrBlockOfCfgFn, ir_block_of_cfg);
    BINE_PTR_FIELD(BineIrGetInstFn, ir_get_inst);
    BINE_PTR_FIELD(BineIrReadArgsFn, ir_read_args);
    BINE_PTR_FIELD(BineIrGetPhiFn, ir_get_phi);
    BINE_PTR_FIELD(BineIrSetPhiInAtFn, ir_set_phi_incoming_at);
    BINE_PTR_FIELD(BineIrCountFn, ir_mem_count);
    BINE_PTR_FIELD(BineIrGetMemFn, ir_get_mem);
    BINE_PTR_FIELD(BineIrMemNameFn, ir_mem_name);
    BINE_PTR_FIELD(BineIrMutPassFn, ir_eliminate_local_ballots);
    BINE_PTR_FIELD(BineIrMutPassFn, ir_apply_integer_interp_fix);
    BINE_PTR_FIELD(BineIrDumpFn, ir_dump);
    BINE_PTR_FIELD(BineIrBlockSuccsFn, ir_block_succs);

    /* Def-use index. */
    BINE_PTR_FIELD(BineIrUsesBuildFn, ir_uses_build);
    BINE_PTR_FIELD(BineIrUsesDestroyFn, ir_uses_destroy);
    BINE_PTR_FIELD(BineIrUsesForValFn, ir_uses_for_value);
    BINE_PTR_FIELD(BineIrUsesCountFn, ir_uses_count);

    /* Neutral plan analyzers. */
    BINE_PTR_FIELD(BineAnalyzeMotionFn, analyze_motion_plan);
    BINE_PTR_FIELD(BineAnalyzeUpscaleFn, analyze_upscale);

    /* Neutral SPIR-V generation + aux generators. */
    BINE_PTR_FIELD(const BineSpirvModuleOps *, spv_module_ops);
    BINE_PTR_FIELD(const BineSpirvBuilderOps *, spv_builder_ops);
    BINE_PTR_FIELD(BineSpvEmitFn, spv_emit);
    BINE_PTR_FIELD(BineSpvEmitAuxTessFn, spv_emit_aux_tess);
    BINE_PTR_FIELD(BineSpvEmitDiscardFn, spv_emit_discard_fragment);
    BINE_PTR_FIELD(BineAnalyzeWave64Fn, analyze_wave64);
} BineShaderCoreApi;

BINE_STATIC_ASSERT(sizeof(BineShaderCoreApi) % 8u == 0u,
                   "BineShaderCoreApi must be 8-byte aligned");

static inline void bine_shader_core_api_init(BineShaderCoreApi *api) {
    if (api == NULL) {
        return;
    }
    bine_base_zero(api, sizeof(*api));
    api->struct_size = (uint32_t)sizeof(*api);
    api->abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
}

typedef struct BineShaderFrontendBuildContext {
    uint32_t struct_size;
    uint32_t abi_version;
    BINE_PTR_FIELD(const BineShaderCoreApi *, api);
    BINE_PTR_FIELD(BineShaderCfgHandle, cfg);
    BINE_PTR_FIELD(BineShaderIrHandle, ir);
    BINE_PTR_FIELD(const BineShaderRegisterModel *, reg_model);
    BINE_PTR_FIELD(BineShaderStageInterface *, stage_iface);
} BineShaderFrontendBuildContext;

static inline void bine_shader_frontend_build_context_init(BineShaderFrontendBuildContext *ctx) {
    if (ctx == NULL) {
        return;
    }
    bine_base_zero(ctx, sizeof(*ctx));
    ctx->struct_size = (uint32_t)sizeof(*ctx);
    ctx->abi_version = BINE_SHADER_FRONTEND_ABI_VERSION;
}

typedef const BineShaderCoreApi *(*BineShaderCoreGetApiFn)(void);
typedef const BineShaderFrontendVtable *(*BineShaderFrontendGetVtableFn)(void);

const BineShaderCoreApi *bine_shader_core_get_api(void);
const BineShaderFrontendVtable *BineShaderFrontendGetVtable(void);

int bine_shader_core_compile_with_frontend(
    const BineShaderCoreApi *core_api, const BineShaderFrontendVtable *frontend,
    const void *code_bytes, uint64_t code_size, uint32_t stage_hint,
    const BineShaderStageInterface *stage_iface, const BineSpirvEmitOptions *options,
    BineSpvWordsSinkFn spirv_sink, void *spirv_ctx, char *err_reason, uint32_t err_reason_cap,
    char *err_detail, uint32_t err_detail_cap);

BINE_EXTERN_C_END

#endif /* BINE_SHADER_FRONTEND_ABI_H */
