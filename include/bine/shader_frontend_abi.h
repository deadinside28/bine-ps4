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
    BINE_SHADER_FRONTEND_F16   = 8,
    BINE_SHADER_TYPE_F32       = 9,
    BINE_SHADER_TYPE_F64       = 10
} BineShaderIrType;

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
    BINE_SHADER_RESOURCE_SAMPLER       = 6
} BineShaderResourceKind;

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

BINE_EXTERN_C_END

#endif /* BINE_SHADER_FRONTEND_ABI_H */
