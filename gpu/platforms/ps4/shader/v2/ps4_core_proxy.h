// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: MPL-2.0
// Pure C99 ABI proxy (`BineShaderCoreApi` + `<spirv/unified1/spirv.hpp>`) used inside
// `gpu/platforms/ps4/` so `bine-ps4` never includes internal `bine` C++ headers or `<sirit/sirit.h>`.
#pragma once

#include <array>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <spirv/unified1/spirv.hpp11>

#include "bine/shader_frontend_abi.h"
#include "platform/ps4_core_api.h"

#ifndef BINE_STANDALONE_PS4
extern "C" const BineShaderCoreApi* bine_shader_core_get_api(void);
#endif

namespace GcnV2::Ps4Abi {

[[nodiscard]] inline const BineShaderCoreApi* CoreApi() noexcept {
    if (const auto* api = BinePs4::CoreApi();
        api != nullptr && api->struct_size >= sizeof(BineCoreApi) &&
        api->shader_core_api != nullptr) {
        return api->shader_core_api;
    }
#ifndef BINE_STANDALONE_PS4
    return bine_shader_core_get_api();
#else
    return nullptr;
#endif
}

[[nodiscard]] inline bool HostDeferLaneSelect() noexcept {
    const auto* api = CoreApi();
    return api != nullptr && api->host_defer_lane_select != nullptr &&
           api->host_defer_lane_select() != 0;
}
[[nodiscard]] inline bool HostLaneRegions() noexcept {
    const auto* api = CoreApi();
    return api != nullptr && api->host_lane_regions != nullptr && api->host_lane_regions() != 0;
}
[[nodiscard]] inline bool HostAccessWords() noexcept {
    const auto* api = CoreApi();
    return api != nullptr && api->host_access_words != nullptr && api->host_access_words() != 0;
}
[[nodiscard]] inline bool HostExportF16Direct() noexcept {
    const auto* api = CoreApi();
    return api != nullptr && api->host_export_f16_direct != nullptr &&
           api->host_export_f16_direct() != 0;
}
[[nodiscard]] inline bool HostAllowImageMods() noexcept {
    const auto* api = CoreApi();
    return api != nullptr && api->host_allow_image_mods != nullptr &&
           api->host_allow_image_mods() != 0;
}
[[nodiscard]] inline bool HostDeferStats() noexcept {
    const auto* api = CoreApi();
    return api != nullptr && api->host_defer_stats != nullptr && api->host_defer_stats() != 0;
}

inline constexpr uint32_t NoValue = BINE_SHADER_NO_VALUE;
inline constexpr uint32_t NoBlock = BINE_SHADER_NO_BLOCK;
inline constexpr uint32_t NoVar = BINE_SHADER_NO_VAR;
inline constexpr uint8_t NoArg = BINE_SHADER_NO_ARG;
inline constexpr uint32_t NoSlot = BINE_SHADER_NO_SLOT;

enum class Type : uint8_t {
    Undefined = BINE_SHADER_TYPE_UNDEFINED,
    U1 = BINE_SHADER_TYPE_U1,
    B32 = BINE_SHADER_TYPE_B32,
    B64 = BINE_SHADER_TYPE_B64,
    F16 = BINE_SHADER_TYPE_F16,
    F32 = BINE_SHADER_TYPE_F32,
    F64 = BINE_SHADER_TYPE_F64,
};

[[nodiscard]] constexpr uint32_t BitWidth(Type t) noexcept {
    switch (t) {
    case Type::U1: return 1;
    case Type::F16: return 16;
    case Type::B32:
    case Type::F32: return 32;
    case Type::B64:
    case Type::F64: return 64;
    default: return 0;
    }
}

[[nodiscard]] constexpr bool IsFloat(Type t) noexcept {
    return t == Type::F16 || t == Type::F32 || t == Type::F64;
}

[[nodiscard]] constexpr Type StorageType(Type t) noexcept {
    switch (t) {
    case Type::U1: return Type::U1;
    case Type::F16:
    case Type::F32:
    case Type::B32: return Type::B32;
    case Type::F64:
    case Type::B64: return Type::B64;
    default: return Type::Undefined;
    }
}

enum class Op : uint16_t {
    Undef = BINE_IR_OP_UNDEF,
    Const = BINE_IR_OP_CONST,
    Copy = BINE_IR_OP_COPY,
    Bitcast = BINE_IR_OP_BITCAST,
    Make64 = BINE_IR_OP_MAKE64,
    Lo32 = BINE_IR_OP_LO32,
    Hi32 = BINE_IR_OP_HI32,
    ZeroExtend = BINE_IR_OP_ZERO_EXTEND,
    SignExtend = BINE_IR_OP_SIGN_EXTEND,
    IAdd = BINE_IR_OP_IADD,
    ISub = BINE_IR_OP_ISUB,
    IMul = BINE_IR_OP_IMUL,
    IMulHi = BINE_IR_OP_IMUL_HI,
    IMin = BINE_IR_OP_IMIN,
    IMax = BINE_IR_OP_IMAX,
    IAbs = BINE_IR_OP_IABS,
    INeg = BINE_IR_OP_INEG,
    FAdd = BINE_IR_OP_FADD,
    FSub = BINE_IR_OP_FSUB,
    FMul = BINE_IR_OP_FMUL,
    FFma = BINE_IR_OP_FFMA,
    FMin = BINE_IR_OP_FMIN,
    FMax = BINE_IR_OP_FMAX,
    FMin3 = BINE_IR_OP_FMIN3,
    FMax3 = BINE_IR_OP_FMAX3,
    FMed3 = BINE_IR_OP_FMED3,
    FNeg = BINE_IR_OP_FNEG,
    FAbs = BINE_IR_OP_FABS,
    FFloor = BINE_IR_OP_FFLOOR,
    FCeil = BINE_IR_OP_FCEIL,
    FTrunc = BINE_IR_OP_FTRUNC,
    FRndNe = BINE_IR_OP_FRND_NE,
    FFract = BINE_IR_OP_FFRACT,
    FExp2 = BINE_IR_OP_FEXP2,
    FLog2 = BINE_IR_OP_FLOG2,
    FRcp = BINE_IR_OP_FRCP,
    FRsqrt = BINE_IR_OP_FRSQRT,
    FSqrt = BINE_IR_OP_FSQRT,
    FSin = BINE_IR_OP_FSIN,
    FCos = BINE_IR_OP_FCOS,
    FLdexp = BINE_IR_OP_FLDEXP,
    FConvert = BINE_IR_OP_FCONVERT,
    FIsNan = BINE_IR_OP_FIS_NAN,
    FIsInf = BINE_IR_OP_FIS_INF,
    FPClass = BINE_IR_OP_FP_CLASS,
    FCmp = BINE_IR_OP_FCMP,
    ICmp = BINE_IR_OP_ICMP,
    And = BINE_IR_OP_AND,
    Or = BINE_IR_OP_OR,
    Xor = BINE_IR_OP_XOR,
    Not = BINE_IR_OP_NOT,
    Shl = BINE_IR_OP_SHL,
    ShrL = BINE_IR_OP_SHR_L,
    ShrA = BINE_IR_OP_SHR_A,
    BitReverse = BINE_IR_OP_BIT_REVERSE,
    BitCount = BINE_IR_OP_BIT_COUNT,
    FindLsb = BINE_IR_OP_FIND_LSB,
    FindMsb = BINE_IR_OP_FIND_MSB,
    FindSMsb = BINE_IR_OP_FIND_SMSB,
    Bfe = BINE_IR_OP_BFE,
    Bfi = BINE_IR_OP_BFI,
    Bfm = BINE_IR_OP_BFM,
    AlignBit = BINE_IR_OP_ALIGN_BIT,
    AlignByte = BINE_IR_OP_ALIGN_BYTE,
    SadU32 = BINE_IR_OP_SAD_U32,
    Select = BINE_IR_OP_SELECT,
    LaneSelect = BINE_IR_OP_LANE_SELECT,
    LaneMask = BINE_IR_OP_LANE_MASK,
    LaneRegionBegin = BINE_IR_OP_LANE_REGION_BEGIN,
    LaneRegionEnd = BINE_IR_OP_LANE_REGION_END,
    Ballot = BINE_IR_OP_BALLOT,
    QuadMask = BINE_IR_OP_QUAD_MASK,
    Mbcnt = BINE_IR_OP_MBCNT,
    ReadLane = BINE_IR_OP_READ_LANE,
    ReadFirstLane = BINE_IR_OP_READ_FIRST_LANE,
    WriteLane = BINE_IR_OP_WRITE_LANE,
    CvtFToI = BINE_IR_OP_CVT_FTOI,
    CvtFToU = BINE_IR_OP_CVT_FTOU,
    CvtIToF = BINE_IR_OP_CVT_ITOF,
    CvtUToF = BINE_IR_OP_CVT_UTOF,
    F32ToF16 = BINE_IR_OP_F32_TO_F16,
    F16ToF32 = BINE_IR_OP_F16_TO_F32,
    Pack2xF16 = BINE_IR_OP_PACK_2XF16,
    UnpackF16 = BINE_IR_OP_UNPACK_F16,
    PackNormU16 = BINE_IR_OP_PACK_NORM_U16,
    PackNormI16 = BINE_IR_OP_PACK_NORM_I16,
    PackU16 = BINE_IR_OP_PACK_U16,
    PackI16 = BINE_IR_OP_PACK_I16,
    PackU8 = BINE_IR_OP_PACK_U8,
    ScalarLoad = BINE_IR_OP_SCALAR_LOAD,
    BufferLoad = BINE_IR_OP_BUFFER_LOAD,
    BufferStore = BINE_IR_OP_BUFFER_STORE,
    BufferAtomic = BINE_IR_OP_BUFFER_ATOMIC,
    ImageSample = BINE_IR_OP_IMAGE_SAMPLE,
    ImageGather = BINE_IR_OP_IMAGE_GATHER,
    ImageLoad = BINE_IR_OP_IMAGE_LOAD,
    ImageStore = BINE_IR_OP_IMAGE_STORE,
    ImageAtomic = BINE_IR_OP_IMAGE_ATOMIC,
    ImageQuery = BINE_IR_OP_IMAGE_QUERY,
    SharedLoad = BINE_IR_OP_SHARED_LOAD,
    SharedStore = BINE_IR_OP_SHARED_STORE,
    SharedAtomic = BINE_IR_OP_SHARED_ATOMIC,
    DataAppend = BINE_IR_OP_DATA_APPEND,
    DataConsume = BINE_IR_OP_DATA_CONSUME,
    Export = BINE_IR_OP_EXPORT,
    Interp = BINE_IR_OP_INTERP,
    CacheOp = BINE_IR_OP_CACHE_OP,
    Barrier = BINE_IR_OP_BARRIER,
    EmitVertex = BINE_IR_OP_EMIT_VERTEX,
    EndPrimitive = BINE_IR_OP_END_PRIMITIVE,
    Demote = BINE_IR_OP_DEMOTE,
    Opaque = BINE_IR_OP_OPAQUE,
    Nop = BINE_IR_OP_NOP,
    Count = BINE_IR_OP_COUNT,
};

[[nodiscard]] constexpr bool IsMemoryOp(Op op) noexcept {
    return uint16_t(op) >= uint16_t(Op::ScalarLoad) && uint16_t(op) <= uint16_t(Op::CacheOp);
}

enum class FpCond : uint8_t {
    F = BINE_IR_FP_F, Lt = BINE_IR_FP_LT, Eq = BINE_IR_FP_EQ, Le = BINE_IR_FP_LE,
    Gt = BINE_IR_FP_GT, Lg = BINE_IR_FP_LG, Ge = BINE_IR_FP_GE, O = BINE_IR_FP_O,
    U = BINE_IR_FP_U, Tru = BINE_IR_FP_TRU, Nlt = BINE_IR_FP_NLT, Nle = BINE_IR_FP_NLE,
    Ngt = BINE_IR_FP_NGT, Nge = BINE_IR_FP_NGE, Nlg = BINE_IR_FP_NLG,
};

enum class IntCond : uint8_t {
    Eq = BINE_IR_INT_EQ, Ne = BINE_IR_INT_NE, Lt = BINE_IR_INT_LT, Le = BINE_IR_INT_LE,
    Gt = BINE_IR_INT_GT, Ge = BINE_IR_INT_GE, F = BINE_IR_INT_F, Tru = BINE_IR_INT_TRU,
};

enum OpFlags : uint32_t {
    FlagSigned = BINE_IR_FLAG_SIGNED,
    FlagHigh = BINE_IR_FLAG_HIGH,
    FlagRoundZero = BINE_IR_FLAG_ROUND_ZERO,
    FlagAbs0 = BINE_IR_FLAG_ABS0,
    FlagAbs1 = BINE_IR_FLAG_ABS1,
    FlagAbs2 = BINE_IR_FLAG_ABS2,
    FlagNeg0 = BINE_IR_FLAG_NEG0,
    FlagNeg1 = BINE_IR_FLAG_NEG1,
    FlagNeg2 = BINE_IR_FLAG_NEG2,
    FlagClamp = BINE_IR_FLAG_CLAMP,
    FlagOmodX2 = BINE_IR_FLAG_OMOD_X2,
    FlagOmodX4 = BINE_IR_FLAG_OMOD_X4,
    FlagOmodHalf = BINE_IR_FLAG_OMOD_HALF,
    FlagRegionMerge = BINE_IR_FLAG_REGION_MERGE,
};

enum class ValueKind : uint8_t {
    Entry = BINE_IR_VALUE_ENTRY,
    Inst = BINE_IR_VALUE_INST,
    Phi = BINE_IR_VALUE_PHI,
};

enum class MemKind : uint8_t {
    ScalarLoad = BINE_IR_MEM_SCALAR_LOAD,
    BufferLoad = BINE_IR_MEM_BUFFER_LOAD,
    BufferStore = BINE_IR_MEM_BUFFER_STORE,
    BufferAtomic = BINE_IR_MEM_BUFFER_ATOMIC,
    Swizzle = BINE_IR_MEM_SWIZZLE,
    ImageSample = BINE_IR_MEM_IMAGE_SAMPLE,
    ImageGather = BINE_IR_MEM_IMAGE_GATHER,
    ImageLoad = BINE_IR_MEM_IMAGE_LOAD,
    ImageStore = BINE_IR_MEM_IMAGE_STORE,
    ImageAtomic = BINE_IR_MEM_IMAGE_ATOMIC,
    ImageQuery = BINE_IR_MEM_IMAGE_QUERY,
    SharedLoad = BINE_IR_MEM_SHARED_LOAD,
    SharedStore = BINE_IR_MEM_SHARED_STORE,
    SharedAtomic = BINE_IR_MEM_SHARED_ATOMIC,
    DataAppend = BINE_IR_MEM_DATA_APPEND,
    DataConsume = BINE_IR_MEM_DATA_CONSUME,
    Export = BINE_IR_MEM_EXPORT,
    Interp = BINE_IR_MEM_INTERP,
    Clock = BINE_IR_MEM_CLOCK,
    CacheOp = BINE_IR_MEM_CACHE_OP,
};

enum class MemSpace : uint8_t {
    Constant = BINE_IR_MEM_SPACE_CONSTANT,
    Global = BINE_IR_MEM_SPACE_GLOBAL,
    Image = BINE_IR_MEM_SPACE_IMAGE,
    Shared = BINE_IR_MEM_SPACE_SHARED,
    Gds = BINE_IR_MEM_SPACE_GDS,
    Export = BINE_IR_MEM_SPACE_EXPORT,
    Interp = BINE_IR_MEM_SPACE_INTERP,
    None = BINE_IR_MEM_SPACE_NONE,
};

enum MemAccess : uint8_t {
    MemRead = BINE_IR_MEM_ACCESS_READ,
    MemWrite = BINE_IR_MEM_ACCESS_WRITE,
    MemAtomic = BINE_IR_MEM_ACCESS_ATOMIC,
};

enum MemFlags : uint32_t {
    MemOffen = BINE_IR_MEM_OFFEN,
    MemIdxen = BINE_IR_MEM_IDXEN,
    MemAddr64 = BINE_IR_MEM_ADDR64,
    MemLds = BINE_IR_MEM_LDS,
    MemGlc = BINE_IR_MEM_GLC,
    MemSlc = BINE_IR_MEM_SLC,
    MemTfe = BINE_IR_MEM_TFE,
    MemLwe = BINE_IR_MEM_LWE,
    MemUnrm = BINE_IR_MEM_UNRM,
    MemR128 = BINE_IR_MEM_R128,
    MemImmOffset = BINE_IR_MEM_IMM_OFFSET,
    MemDual = BINE_IR_MEM_DUAL,
    MemGds = BINE_IR_MEM_GDS,
    MemStride = BINE_IR_MEM_STRIDE,
    MemSrc2 = BINE_IR_MEM_SRC2,
    MemSigned = BINE_IR_MEM_SIGNED,
    MemTyped = BINE_IR_MEM_TYPED,
    MemFormatted = BINE_IR_MEM_FORMATTED,
    MemCompare = BINE_IR_MEM_COMPARE,
    MemCompr = BINE_IR_MEM_COMPR,
    MemDone = BINE_IR_MEM_DONE,
    MemVm = BINE_IR_MEM_VM,
    MemDa = BINE_IR_MEM_DA,
};

enum ImageMod : uint32_t {
    ImageModLod = BINE_IR_IMAGE_MOD_LOD,
    ImageModLodBias = BINE_IR_IMAGE_MOD_LOD_BIAS,
    ImageModLodClamp = BINE_IR_IMAGE_MOD_LOD_CLAMP,
    ImageModDerivative = BINE_IR_IMAGE_MOD_DERIVATIVE,
    ImageModCoarseDerivative = BINE_IR_IMAGE_MOD_COARSE_DERIVATIVE,
    ImageModLevel0 = BINE_IR_IMAGE_MOD_LEVEL0,
    ImageModPcf = BINE_IR_IMAGE_MOD_PCF,
    ImageModOffset = BINE_IR_IMAGE_MOD_OFFSET,
};

[[nodiscard]] constexpr uint32_t WordsOfBytes(uint32_t bytes) noexcept {
    return bytes < 4 ? 1u : bytes / 4u;
}

[[nodiscard]] constexpr Op MemOpcode(MemKind kind) noexcept {
    switch (kind) {
    case MemKind::ScalarLoad:
    case MemKind::Clock: return Op::ScalarLoad;
    case MemKind::BufferLoad: return Op::BufferLoad;
    case MemKind::BufferStore: return Op::BufferStore;
    case MemKind::BufferAtomic: return Op::BufferAtomic;
    case MemKind::Swizzle: return Op::SharedLoad;
    case MemKind::ImageSample: return Op::ImageSample;
    case MemKind::ImageGather: return Op::ImageGather;
    case MemKind::ImageLoad: return Op::ImageLoad;
    case MemKind::ImageStore: return Op::ImageStore;
    case MemKind::ImageAtomic: return Op::ImageAtomic;
    case MemKind::ImageQuery: return Op::ImageQuery;
    case MemKind::SharedLoad: return Op::SharedLoad;
    case MemKind::SharedStore: return Op::SharedStore;
    case MemKind::SharedAtomic: return Op::SharedAtomic;
    case MemKind::DataAppend: return Op::DataAppend;
    case MemKind::DataConsume: return Op::DataConsume;
    case MemKind::Export: return Op::Export;
    case MemKind::Interp: return Op::Interp;
    case MemKind::CacheOp: return Op::CacheOp;
    }
    return Op::CacheOp;
}

enum class EdgeKind : uint8_t {
    Fallthrough = BINE_CFG_EDGE_FALLTHROUGH,
    Taken = BINE_CFG_EDGE_TAKEN,
    ConditionalTrue = BINE_CFG_EDGE_CONDITIONAL_TRUE,
    ConditionalFalse = BINE_CFG_EDGE_CONDITIONAL_FALSE,
    Indirect = BINE_CFG_EDGE_INDIRECT,
    End = BINE_CFG_EDGE_END,
};

enum class BranchCond : uint8_t {
    None = BINE_CFG_BRANCH_NONE,
    CondZero = BINE_CFG_BRANCH_COND_ZERO,
    CondNonZero = BINE_CFG_BRANCH_COND_NONZERO,
    CarryZero = BINE_CFG_BRANCH_CARRY_ZERO,
    CarryNonZero = BINE_CFG_BRANCH_CARRY_NONZERO,
    ExecZero = BINE_CFG_BRANCH_EXEC_ZERO,
    ExecNonZero = BINE_CFG_BRANCH_EXEC_NONZERO,
    LaneTrue = BINE_CFG_BRANCH_LANE_TRUE,
    LaneFalse = BINE_CFG_BRANCH_LANE_FALSE,
    Indirect = BINE_CFG_BRANCH_INDIRECT,
    End = BINE_CFG_BRANCH_END,
    Scc0 = CondZero,
    Scc1 = CondNonZero,
    Vccz = CarryZero,
    Vccnz = CarryNonZero,
    Execz = ExecZero,
    Execnz = ExecNonZero,
};

struct Edge {
    uint32_t target = NoBlock;
    EdgeKind kind = EdgeKind::End;
    bool divergent = false;
};

struct CfgBlockInfo {
    uint32_t begin_pc = 0;
    uint32_t end_pc = 0;
    uint32_t begin_index = 0;
    uint32_t end_index = 0;
    uint32_t succ_count = 0;
    uint32_t pred_count = 0;
    BranchCond cond = BranchCond::None;
    bool divergent = false;
    bool exec_write = false;
    bool exec_restore = false;
    bool unreachable = false;
};

struct ValueInfo {
    Type type = Type::Undefined;
    bool uniform = false;
    ValueKind kind = ValueKind::Entry;
    uint32_t var = NoVar;
    uint32_t block = NoBlock;
    uint32_t index = 0;
    uint64_t entry_bits = 0;
};

enum class ImageQueryOp : uint8_t {
    None = BINE_SHADER_IMAGE_QUERY_NONE,
    ResInfo = BINE_SHADER_IMAGE_QUERY_RESINFO,
    Lod = BINE_SHADER_IMAGE_QUERY_LOD,
    OrderedCount = BINE_SHADER_IMAGE_QUERY_ORDERED_COUNT,
};

enum class AtomicOp : uint8_t {
    None = BINE_SHADER_ATOMIC_NONE,
    Add = BINE_SHADER_ATOMIC_ADD,
    Sub = BINE_SHADER_ATOMIC_SUB,
    Swap = BINE_SHADER_ATOMIC_SWAP,
    CmpSwap = BINE_SHADER_ATOMIC_CMP_SWAP,
    SMin = BINE_SHADER_ATOMIC_SMIN,
    UMin = BINE_SHADER_ATOMIC_UMIN,
    SMax = BINE_SHADER_ATOMIC_SMAX,
    UMax = BINE_SHADER_ATOMIC_UMAX,
    And = BINE_SHADER_ATOMIC_AND,
    Or = BINE_SHADER_ATOMIC_OR,
    Xor = BINE_SHADER_ATOMIC_XOR,
    Inc = BINE_SHADER_ATOMIC_INC,
    Dec = BINE_SHADER_ATOMIC_DEC,
    FMin = BINE_SHADER_ATOMIC_FMIN,
    FMax = BINE_SHADER_ATOMIC_FMAX,
    FAdd = BINE_SHADER_ATOMIC_FADD,
};

struct MemInfo {
    MemKind kind = MemKind::ScalarLoad;
    MemSpace space = MemSpace::Constant;
    uint8_t access = 0;
    uint8_t word = 0;
    uint8_t words = 1;
    uint32_t group = NoBlock;
    uint8_t data_words = 0;
    uint8_t size = 0;
    uint8_t address_arg = NoArg;
    uint8_t address_words = 0;
    uint8_t exec_arg = NoArg;
    uint8_t index_arg = NoArg;
    uint8_t offset_arg = NoArg;
    uint8_t soffset_arg = NoArg;
    uint8_t resource_arg = NoArg;
    uint8_t resource_dwords = 0;
    uint8_t sampler_arg = NoArg;
    uint8_t sampler_dwords = 0;
    uint8_t data_arg = NoArg;
    uint8_t ds_offset0 = 0;
    uint8_t ds_offset1 = 0;
    uint16_t ds_offset = 0;
    uint8_t interp_mode = 0;
    uint8_t interp_source = 0;
    uint8_t attr = 0;
    uint8_t chan = 0;
    uint8_t exp_en = 0;
    uint8_t exp_target = 0;
    uint16_t dfmt = 0;
    uint16_t nfmt = 0;
    uint32_t flags = 0;
    uint32_t offset = 0;
    uint32_t image_mods = 0;
    uint32_t platform_flags = 0;
    uint8_t dmask = 0;
    AtomicOp atomic_op = AtomicOp::None;
    ImageQueryOp image_query_op = ImageQueryOp::None;
    bool return_old = false;
    uint16_t name = 0;

    [[nodiscard]] BineShaderMemInfo ToAbi() const noexcept {
        BineShaderMemInfo o{};
        o.kind = uint8_t(kind);
        o.space = uint8_t(space);
        o.access = access;
        o.word = word;
        o.words = words;
        o.group = group;
        o.data_words = data_words;
        o.size = size;
        o.address_arg = address_arg;
        o.address_words = address_words;
        o.exec_arg = exec_arg;
        o.index_arg = index_arg;
        o.offset_arg = offset_arg;
        o.soffset_arg = soffset_arg;
        o.resource_arg = resource_arg;
        o.resource_dwords = resource_dwords;
        o.sampler_arg = sampler_arg;
        o.sampler_dwords = sampler_dwords;
        o.data_arg = data_arg;
        o.ds_offset0 = ds_offset0;
        o.ds_offset1 = ds_offset1;
        o.ds_offset = ds_offset;
        o.interp_mode = interp_mode;
        o.interp_source = interp_source;
        o.attr = attr;
        o.chan = chan;
        o.exp_en = exp_en;
        o.exp_target = exp_target;
        o.dfmt = dfmt;
        o.nfmt = nfmt;
        o.flags = flags;
        o.offset = offset;
        o.image_mods = image_mods;
        o.platform_flags = platform_flags;
        o.dmask = dmask;
        o.atomic_op = uint8_t(atomic_op);
        o.image_query_op = uint8_t(image_query_op);
        o.return_old = return_old ? 1u : 0u;
        o.name = name;
        return o;
    }

    [[nodiscard]] static MemInfo FromAbi(const BineShaderMemInfo& i) noexcept {
        MemInfo m{};
        m.kind = static_cast<MemKind>(i.kind);
        m.space = static_cast<MemSpace>(i.space);
        m.access = i.access;
        m.word = i.word;
        m.words = i.words;
        m.group = i.group;
        m.data_words = i.data_words;
        m.size = i.size;
        m.address_arg = i.address_arg;
        m.address_words = i.address_words;
        m.exec_arg = i.exec_arg;
        m.index_arg = i.index_arg;
        m.offset_arg = i.offset_arg;
        m.soffset_arg = i.soffset_arg;
        m.resource_arg = i.resource_arg;
        m.resource_dwords = i.resource_dwords;
        m.sampler_arg = i.sampler_arg;
        m.sampler_dwords = i.sampler_dwords;
        m.data_arg = i.data_arg;
        m.ds_offset0 = i.ds_offset0;
        m.ds_offset1 = i.ds_offset1;
        m.ds_offset = i.ds_offset;
        m.interp_mode = i.interp_mode;
        m.interp_source = i.interp_source;
        m.attr = i.attr;
        m.chan = i.chan;
        m.exp_en = i.exp_en;
        m.exp_target = i.exp_target;
        m.dfmt = i.dfmt;
        m.nfmt = i.nfmt;
        m.flags = i.flags;
        m.offset = i.offset;
        m.image_mods = i.image_mods;
        m.platform_flags = i.platform_flags;
        m.dmask = i.dmask;
        m.atomic_op = static_cast<AtomicOp>(i.atomic_op);
        m.image_query_op = static_cast<ImageQueryOp>(i.image_query_op);
        m.return_old = i.return_old != 0;
        m.name = i.name;
        return m;
    }
};

struct InstInfo {
    Op op = Op::Nop;
    Type type = Type::Undefined;
    bool uniform = true;
    uint32_t flags = 0;
    uint32_t imm = 0;
    uint32_t pc = 0;
    uint32_t result = NoValue;
    uint32_t arg_begin = 0;
    uint32_t arg_count = 0;

    [[nodiscard]] BineShaderInstInfo ToAbi() const noexcept {
        BineShaderInstInfo o{};
        o.op = uint16_t(op);
        o.type = uint8_t(type);
        o.uniform = uniform ? 1u : 0u;
        o.flags = flags;
        o.imm = imm;
        o.pc = pc;
        o.result = result;
        o.arg_begin = arg_begin;
        o.arg_count = arg_count;
        return o;
    }

    [[nodiscard]] static InstInfo FromAbi(const BineShaderInstInfo& i) noexcept {
        InstInfo o{};
        o.op = static_cast<Op>(i.op);
        o.type = static_cast<Type>(i.type);
        o.uniform = i.uniform != 0;
        o.flags = i.flags;
        o.imm = i.imm;
        o.pc = i.pc;
        o.result = i.result;
        o.arg_begin = i.arg_begin;
        o.arg_count = i.arg_count;
        return o;
    }
};

struct PhiInfo {
    uint32_t result = NoValue;
    uint32_t var = NoVar;
    Type type = Type::Undefined;
    bool uniform = true;
    uint32_t arg_begin = 0;
    uint32_t arg_count = 0;
};

struct IrBlockInfo {
    uint32_t cfg_block = NoBlock;
    uint32_t order = 0;
    uint32_t begin_pc = 0;
    uint32_t end_pc = 0;
    bool divergent = false;
    BranchCond cond = BranchCond::None;
    uint32_t branch_cond = NoValue;
    uint32_t phi_count = 0;
    uint32_t inst_count = 0;
};

struct ArgList {
    const uint32_t* ptr = nullptr;
    size_t len = 0;
    constexpr ArgList() noexcept = default;
    constexpr ArgList(std::initializer_list<uint32_t> l) noexcept : ptr{l.begin()}, len{l.size()} {}
    constexpr ArgList(std::span<const uint32_t> s) noexcept : ptr{s.data()}, len{s.size()} {}
    template <size_t N>
    constexpr ArgList(const std::array<uint32_t, N>& a) noexcept : ptr{a.data()}, len{N} {}
    ArgList(const std::vector<uint32_t>& v) noexcept : ptr{v.data()}, len{v.size()} {}
    [[nodiscard]] constexpr const uint32_t* data() const noexcept { return ptr; }
    [[nodiscard]] constexpr size_t size() const noexcept { return len; }
    [[nodiscard]] constexpr bool empty() const noexcept { return len == 0; }
};

class CfgState {
public:
    CfgState() = default;
    explicit CfgState(BineShaderCfgHandle h) noexcept : handle_{h} {}
    ~CfgState() { Reset(); }
    CfgState(const CfgState& other) {
        if (other.handle_ != nullptr) {
            if (const auto* api = CoreApi(); api != nullptr && api->cfg_clone != nullptr) {
                handle_ = api->cfg_clone(other.handle_);
            }
        }
    }
    CfgState& operator=(const CfgState& other) {
        if (this == &other) return *this;
        Reset();
        if (other.handle_ != nullptr) {
            if (const auto* api = CoreApi(); api != nullptr && api->cfg_clone != nullptr) {
                handle_ = api->cfg_clone(other.handle_);
            }
        }
        return *this;
    }
    CfgState(CfgState&& other) noexcept : handle_{other.handle_}, owns_{other.owns_} {
        other.handle_ = nullptr;
        other.owns_ = true;
    }
    CfgState& operator=(CfgState&& other) noexcept {
        if (this == &other) return *this;
        Reset();
        handle_ = other.handle_;
        owns_ = other.owns_;
        other.handle_ = nullptr;
        other.owns_ = true;
        return *this;
    }

    static CfgState NonOwning(BineShaderCfgHandle h) noexcept {
        CfgState s;
        s.handle_ = h;
        s.owns_ = false;
        return s;
    }

    void EnsureCreated() {
        if (handle_ == nullptr) {
            if (const auto* api = CoreApi(); api != nullptr && api->cfg_create != nullptr) {
                handle_ = api->cfg_create();
                owns_ = true;
            }
        }
    }
    void Reset() noexcept {
        if (handle_ != nullptr) {
            if (owns_) {
                if (const auto* api = CoreApi(); api != nullptr && api->cfg_destroy != nullptr) {
                    api->cfg_destroy(handle_);
                }
            }
            handle_ = nullptr;
            owns_ = true;
        }
    }
    [[nodiscard]] BineShaderCfgHandle Handle() const noexcept { return handle_; }
    [[nodiscard]] bool Valid() const noexcept { return handle_ != nullptr; }

    [[nodiscard]] bool Build(std::span<const BineCfgFlowInst> insts, std::string* err = nullptr,
                             uint32_t* out_pc = nullptr) {
        EnsureCreated();
        const auto* api = CoreApi();
        if (api == nullptr || api->cfg_build == nullptr || handle_ == nullptr) return false;
        char buf[256]{};
        if (api->cfg_build(handle_, insts.data(), uint32_t(insts.size()), buf, sizeof(buf),
                           out_pc) == 0) {
            if (err != nullptr) *err = buf;
            return false;
        }
        return true;
    }
    void AnalyzeExec(std::span<const BineCfgFlowInst> insts) {
        if (const auto* api = CoreApi(); api != nullptr && api->cfg_analyze_exec != nullptr &&
                                         handle_ != nullptr) {
            api->cfg_analyze_exec(handle_, insts.data(), uint32_t(insts.size()));
        }
    }
    [[nodiscard]] bool ComputeDominators(std::string* err = nullptr) {
        const auto* api = CoreApi();
        if (api == nullptr || api->cfg_compute_dominators == nullptr || handle_ == nullptr) return false;
        char buf[256]{};
        if (api->cfg_compute_dominators(handle_, buf, sizeof(buf)) == 0) {
            if (err != nullptr) *err = buf;
            return false;
        }
        return true;
    }
    [[nodiscard]] bool FindLoops(std::string* err = nullptr) {
        const auto* api = CoreApi();
        if (api == nullptr || api->cfg_find_loops == nullptr || handle_ == nullptr) return false;
        char buf[256]{};
        if (api->cfg_find_loops(handle_, buf, sizeof(buf)) == 0) {
            if (err != nullptr) *err = buf;
            return false;
        }
        return true;
    }
    [[nodiscard]] bool Structure(std::string* err = nullptr) {
        const auto* api = CoreApi();
        if (api == nullptr || api->cfg_structure == nullptr || handle_ == nullptr) return false;
        char buf[256]{};
        if (api->cfg_structure(handle_, buf, sizeof(buf)) == 0) {
            if (err != nullptr) *err = buf;
            return false;
        }
        return true;
    }
    void LiftExec(std::span<const BineCfgFlowInst> insts, const BineShaderRegisterModel& model,
                  bool lift_ifs, bool lift_loops, BineCfgExecLiftStats* stats = nullptr) {
        if (const auto* api = CoreApi(); api != nullptr && api->cfg_lift_exec != nullptr &&
                                         handle_ != nullptr) {
            api->cfg_lift_exec(handle_, insts.data(), uint32_t(insts.size()), &model,
                               lift_ifs ? 1 : 0, lift_loops ? 1 : 0, stats);
        }
    }

    [[nodiscard]] uint32_t BlockCount() const noexcept {
        const auto* api = CoreApi();
        return (api != nullptr && api->cfg_block_count != nullptr && handle_ != nullptr)
                   ? api->cfg_block_count(handle_)
                   : 0u;
    }
    [[nodiscard]] uint32_t Entry() const noexcept {
        const auto* api = CoreApi();
        return (api != nullptr && api->cfg_entry != nullptr && handle_ != nullptr)
                   ? api->cfg_entry(handle_)
                   : NoBlock;
    }
    [[nodiscard]] CfgBlockInfo BlockInfo(uint32_t b) const noexcept {
        BineCfgBlockInfo raw{};
        raw.cond = BINE_CFG_BRANCH_NONE;
        if (const auto* api = CoreApi();
            api != nullptr && api->cfg_block_info != nullptr && handle_ != nullptr) {
            api->cfg_block_info(handle_, b, &raw);
        }
        CfgBlockInfo info{};
        info.begin_pc = raw.begin_pc;
        info.end_pc = raw.end_pc;
        info.begin_index = raw.begin_index;
        info.end_index = raw.end_index;
        info.succ_count = raw.succ_count;
        info.pred_count = raw.pred_count;
        info.cond = static_cast<BranchCond>(raw.cond);
        info.divergent = raw.divergent != 0;
        info.exec_write = raw.exec_write != 0;
        info.exec_restore = raw.exec_restore != 0;
        info.unreachable = raw.unreachable != 0;
        return info;
    }
    [[nodiscard]] std::vector<Edge> BlockSuccs(uint32_t b) const {
        const auto* api = CoreApi();
        if (api == nullptr || api->cfg_block_succs == nullptr || handle_ == nullptr) return {};
        const uint32_t n = api->cfg_block_succs(handle_, b, nullptr, 0);
        std::vector<BineCfgEdge> raw(n);
        if (n > 0) api->cfg_block_succs(handle_, b, raw.data(), n);
        std::vector<Edge> out;
        out.reserve(n);
        for (const auto& e : raw) {
            out.push_back(Edge{
                .target = e.target,
                .kind = static_cast<EdgeKind>(e.kind),
                .divergent = e.divergent != 0,
            });
        }
        return out;
    }
    [[nodiscard]] std::vector<uint32_t> BlockPreds(uint32_t b) const {
        const auto* api = CoreApi();
        if (api == nullptr || api->cfg_block_preds == nullptr || handle_ == nullptr) return {};
        const uint32_t n = api->cfg_block_preds(handle_, b, nullptr, 0);
        std::vector<uint32_t> out(n);
        if (n > 0) api->cfg_block_preds(handle_, b, out.data(), n);
        return out;
    }
    [[nodiscard]] uint32_t IndexToPc(uint32_t idx) const noexcept {
        const auto* api = CoreApi();
        return (api != nullptr && api->cfg_index_to_pc != nullptr && handle_ != nullptr)
                   ? api->cfg_index_to_pc(handle_, idx)
                   : 0u;
    }
    [[nodiscard]] uint32_t Idom(uint32_t b) const noexcept {
        uint32_t idom = NoBlock;
        if (const auto* api = CoreApi();
            api != nullptr && api->cfg_dom_info != nullptr && handle_ != nullptr) {
            api->cfg_dom_info(handle_, b, &idom, nullptr);
        }
        return idom;
    }
    [[nodiscard]] bool IsReachable(uint32_t b) const noexcept {
        uint8_t r = 0;
        if (const auto* api = CoreApi();
            api != nullptr && api->cfg_dom_info != nullptr && handle_ != nullptr) {
            api->cfg_dom_info(handle_, b, nullptr, &r);
        }
        return r != 0;
    }
    [[nodiscard]] bool Dominates(uint32_t a, uint32_t b) const noexcept {
        const auto* api = CoreApi();
        return api != nullptr && api->cfg_dominates != nullptr && handle_ != nullptr &&
               api->cfg_dominates(handle_, a, b) != 0;
    }
    [[nodiscard]] BineCfgTreeSummary TreeSummary() const noexcept {
        BineCfgTreeSummary s{};
        if (const auto* api = CoreApi();
            api != nullptr && api->cfg_tree_summary != nullptr && handle_ != nullptr) {
            api->cfg_tree_summary(handle_, &s);
        }
        return s;
    }
    void QueryExecLift(uint32_t cfg_b, uint32_t inst_idx, bool& is_branch, bool& skip,
                       bool& demote, bool& lifted_hdr) const noexcept {
        int ib = 0, sk = 0, dm = 0, lh = 0;
        if (const auto* api = CoreApi();
            api != nullptr && api->cfg_exec_lift_query != nullptr && handle_ != nullptr) {
            api->cfg_exec_lift_query(handle_, cfg_b, inst_idx, &ib, &sk, &dm, &lh);
        }
        is_branch = ib != 0;
        skip = sk != 0;
        demote = dm != 0;
        lifted_hdr = lh != 0;
    }

private:
    BineShaderCfgHandle handle_ = nullptr;
    bool owns_ = true;
};

class IrProgram {
public:
    IrProgram() = default;
    explicit IrProgram(const BineShaderRegisterModel* reg_model) { Reset(reg_model); }
    static IrProgram NonOwning(BineShaderIrHandle h) noexcept {
        IrProgram p;
        p.handle_ = h;
        p.owns_ = false;
        return p;
    }
    ~IrProgram() { Destroy(); }
    IrProgram(const IrProgram& other) {
        if (other.handle_ != nullptr) {
            if (const auto* api = CoreApi(); api != nullptr && api->ir_clone != nullptr) {
                handle_ = api->ir_clone(other.handle_);
                owns_ = true;
            }
        }
    }
    IrProgram& operator=(const IrProgram& other) {
        if (this == &other) return *this;
        Destroy();
        if (other.handle_ != nullptr) {
            if (const auto* api = CoreApi(); api != nullptr && api->ir_clone != nullptr) {
                handle_ = api->ir_clone(other.handle_);
                owns_ = true;
            }
        }
        return *this;
    }
    IrProgram(IrProgram&& other) noexcept : handle_{other.handle_}, owns_{other.owns_} {
        other.handle_ = nullptr;
        other.owns_ = false;
    }
    IrProgram& operator=(IrProgram&& other) noexcept {
        if (this == &other) return *this;
        Destroy();
        handle_ = other.handle_;
        owns_ = other.owns_;
        other.handle_ = nullptr;
        other.owns_ = false;
        return *this;
    }

    void Destroy() noexcept {
        if (owns_ && handle_ != nullptr) {
            if (const auto* api = CoreApi(); api != nullptr && api->ir_destroy != nullptr) {
                api->ir_destroy(handle_);
            }
        }
        handle_ = nullptr;
        owns_ = false;
    }
    void Reset(const BineShaderRegisterModel* reg_model) {
        Destroy();
        if (reg_model != nullptr) {
            reg_model_ = *reg_model;
            has_reg_model_ = true;
        } else {
            has_reg_model_ = false;
        }
        if (const auto* api = CoreApi(); api != nullptr && api->ir_create != nullptr) {
            handle_ = api->ir_create(reg_model);
            owns_ = true;
        }
    }
    [[nodiscard]] BineShaderIrHandle Handle() const noexcept { return handle_; }
    [[nodiscard]] bool Valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] uint32_t VarCount() const noexcept {
        return has_reg_model_ ? reg_model_.total_vars : 0u;
    }
    [[nodiscard]] bool IsExecVar(uint32_t v) const noexcept {
        return has_reg_model_ && v == reg_model_.exec_var;
    }
    [[nodiscard]] uint64_t InitialExecMask() const noexcept {
        if (!has_reg_model_ || reg_model_.native_wave_size >= 64u ||
            reg_model_.native_wave_size == 0u) {
            return ~uint64_t(0);
        }
        return (uint64_t(1) << reg_model_.native_wave_size) - 1u;
    }
    [[nodiscard]] Type VarType(uint32_t v) const noexcept {
        if (!has_reg_model_) return Type::B32;
        for (uint32_t i = 0; i < reg_model_.bank_count && i < BINE_SHADER_FRONTEND_MAX_REG_BANKS; ++i) {
            const auto& b = reg_model_.banks[i];
            if (v >= b.base_var && v < b.base_var + b.count) {
                return static_cast<Type>(b.value_type);
            }
        }
        return Type::B32;
    }
    [[nodiscard]] bool VarUniform(uint32_t v) const noexcept {
        if (!has_reg_model_) return false;
        for (uint32_t i = 0; i < reg_model_.bank_count && i < BINE_SHADER_FRONTEND_MAX_REG_BANKS; ++i) {
            const auto& b = reg_model_.banks[i];
            if (v >= b.base_var && v < b.base_var + b.count) {
                return b.is_uniform != 0;
            }
        }
        return false;
    }

    [[nodiscard]] bool PrepareBlocks(const CfgState& cfg, std::string* err = nullptr) {
        const auto* api = CoreApi();
        if (api == nullptr || api->ir_prepare_blocks == nullptr || handle_ == nullptr) return false;
        char buf[256]{};
        const int n = api->ir_prepare_blocks(handle_, cfg.Handle(), nullptr, 0, buf, sizeof(buf));
        if (n < 0) {
            if (err != nullptr) *err = buf;
            return false;
        }
        return true;
    }
    void InsertPhis(const CfgState& cfg, const std::vector<std::vector<uint32_t>>& def_blocks) {
        const auto* api = CoreApi();
        if (api == nullptr || api->ir_insert_phis == nullptr || handle_ == nullptr) return;
        std::vector<uint32_t> counts(def_blocks.size(), 0);
        std::vector<uint32_t> flat;
        for (size_t i = 0; i < def_blocks.size(); ++i) {
            counts[i] = uint32_t(def_blocks[i].size());
            flat.insert(flat.end(), def_blocks[i].begin(), def_blocks[i].end());
        }
        api->ir_insert_phis(handle_, cfg.Handle(), counts.data(), flat.data());
    }
    uint32_t AddValue(Type t, bool uniform, ValueKind kind, uint32_t var = NoVar,
                      uint64_t entry_bits = 0) {
        const auto* api = CoreApi();
        return (api && api->ir_add_value && handle_)
                   ? api->ir_add_value(handle_, uint32_t(t), uniform ? 1u : 0u, uint8_t(kind),
                                       var, entry_bits)
                   : NoValue;
    }
    uint32_t Undef(Type t, bool uniform) {
        const auto* api = CoreApi();
        return (api && api->ir_undef && handle_)
                   ? api->ir_undef(handle_, uint32_t(t), uniform ? 1u : 0u)
                   : NoValue;
    }
    [[nodiscard]] ValueInfo Value(uint32_t id) const noexcept {
        BineShaderValueInfo raw{};
        raw.var = NoVar;
        raw.block = NoBlock;
        if (const auto* api = CoreApi(); api && api->ir_get_value && handle_) {
            api->ir_get_value(handle_, id, &raw);
        }
        ValueInfo out{};
        out.type = static_cast<Type>(raw.type);
        out.uniform = raw.uniform != 0;
        out.kind = static_cast<ValueKind>(raw.kind);
        out.var = raw.var;
        out.block = raw.block;
        out.index = raw.index;
        out.entry_bits = raw.entry_bits;
        return out;
    }
    void SetValueVar(uint32_t id, uint32_t var) noexcept {
        if (const auto* api = CoreApi(); api && api->ir_set_value_var && handle_) {
            api->ir_set_value_var(handle_, id, var);
        }
    }
    [[nodiscard]] uint32_t ValueCount() const noexcept {
        const auto* api = CoreApi();
        return (api && api->ir_value_count && handle_) ? api->ir_value_count(handle_) : 0u;
    }
    uint32_t AddInst(uint32_t ir_block, Op op, Type t, bool uniform, ArgList args,
                     uint32_t imm = 0, uint32_t flags = 0, uint32_t pc = 0) {
        const auto* api = CoreApi();
        return (api && api->ir_add_inst && handle_)
                   ? api->ir_add_inst(handle_, ir_block, uint16_t(op), uint8_t(t),
                                      uniform ? 1u : 0u, args.data(), uint32_t(args.size()), imm,
                                      flags, pc)
                   : NoValue;
    }
    void AddVoid(uint32_t ir_block, Op op, ArgList args, uint32_t imm = 0, uint32_t flags = 0,
                 uint32_t pc = 0) {
        if (const auto* api = CoreApi(); api && api->ir_add_void && handle_) {
            api->ir_add_void(handle_, ir_block, uint16_t(op), args.data(), uint32_t(args.size()),
                             imm, flags, pc);
        }
    }
    uint32_t AddOpaque(uint32_t ir_block, const char* name, Type t, bool uniform, ArgList args,
                       uint32_t pc) {
        const auto* api = CoreApi();
        return (api && api->ir_add_opaque && handle_)
                   ? api->ir_add_opaque(handle_, ir_block, name, uint8_t(t), uniform ? 1u : 0u,
                                        args.data(), uint32_t(args.size()), pc)
                   : NoValue;
    }
    uint32_t AddMem(const MemInfo& mem, const char* mnemonic) {
        const auto* api = CoreApi();
        if (api == nullptr || api->ir_add_mem == nullptr || handle_ == nullptr) return 0u;
        const BineShaderMemInfo abi = mem.ToAbi();
        return api->ir_add_mem(handle_, &abi, mnemonic);
    }
    void AddUnsupported(const char* reason) {
        if (const auto* api = CoreApi(); api && api->ir_add_unsupported && handle_) {
            api->ir_add_unsupported(handle_, reason);
        }
    }
    void AddStats(const BineShaderIrStats& delta) {
        if (const auto* api = CoreApi(); api && api->ir_add_stats && handle_) {
            api->ir_add_stats(handle_, &delta);
        }
    }
    [[nodiscard]] BineShaderIrStats Stats() const noexcept {
        BineShaderIrStats s{};
        if (const auto* api = CoreApi(); api && api->ir_get_stats && handle_) {
            api->ir_get_stats(handle_, &s);
        }
        return s;
    }
    uint32_t BitcastInBlock(uint32_t ir_block, uint32_t val, Type want, uint32_t pc = 0) {
        const auto* api = CoreApi();
        return (api && api->ir_bitcast_in_block && handle_)
                   ? api->ir_bitcast_in_block(handle_, ir_block, val, uint8_t(want), pc)
                   : val;
    }
    uint32_t ExtendInBlock(uint32_t ir_block, uint32_t val, Type want, bool sign,
                           uint32_t pc = 0) {
        const auto* api = CoreApi();
        return (api && api->ir_extend_in_block && handle_)
                   ? api->ir_extend_in_block(handle_, ir_block, val, uint8_t(want), sign ? 1 : 0, pc)
                   : val;
    }
    uint32_t EnsureInBlock(uint32_t ir_block, uint32_t val, Type want, uint32_t pc = 0) {
        const auto* api = CoreApi();
        return (api && api->ir_ensure_in_block && handle_)
                   ? api->ir_ensure_in_block(handle_, ir_block, val, uint8_t(want), pc)
                   : val;
    }
    void SetBranchCond(uint32_t ir_block, uint32_t cond) {
        if (const auto* api = CoreApi(); api && api->ir_set_block_branch_cond && handle_) {
            api->ir_set_block_branch_cond(handle_, ir_block, cond);
        }
    }
    [[nodiscard]] uint32_t BlockCount() const noexcept {
        const auto* api = CoreApi();
        return (api && api->ir_block_count && handle_) ? api->ir_block_count(handle_) : 0u;
    }
    [[nodiscard]] IrBlockInfo Block(uint32_t ir_block) const noexcept {
        BineShaderIrBlockInfo raw{};
        raw.cfg_block = NoBlock;
        raw.branch_cond = NoValue;
        raw.cond = BINE_CFG_BRANCH_NONE;
        if (const auto* api = CoreApi(); api && api->ir_get_block && handle_) {
            api->ir_get_block(handle_, ir_block, &raw);
        }
        IrBlockInfo out{};
        out.cfg_block = raw.cfg_block;
        out.order = raw.order;
        out.begin_pc = raw.begin_pc;
        out.end_pc = raw.end_pc;
        out.divergent = raw.divergent != 0;
        out.cond = static_cast<BranchCond>(raw.cond);
        out.branch_cond = raw.branch_cond;
        out.phi_count = raw.phi_count;
        out.inst_count = raw.inst_count;
        return out;
    }
    [[nodiscard]] uint32_t BlockOfCfg(uint32_t cfg_block) const noexcept {
        const auto* api = CoreApi();
        return (api && api->ir_block_of_cfg && handle_) ? api->ir_block_of_cfg(handle_, cfg_block)
                                                        : NoBlock;
    }
    [[nodiscard]] InstInfo Inst(uint32_t ir_block, uint32_t inst_idx) const noexcept {
        BineShaderInstInfo raw{};
        raw.result = NoValue;
        if (const auto* api = CoreApi(); api && api->ir_get_inst && handle_) {
            api->ir_get_inst(handle_, ir_block, inst_idx, &raw);
        }
        InstInfo out{};
        out.op = static_cast<Op>(raw.op);
        out.type = static_cast<Type>(raw.type);
        out.uniform = raw.uniform != 0;
        out.flags = raw.flags;
        out.imm = raw.imm;
        out.pc = raw.pc;
        out.result = raw.result;
        out.arg_begin = raw.arg_begin;
        out.arg_count = raw.arg_count;
        return out;
    }
    [[nodiscard]] std::vector<uint32_t> Args(uint32_t begin_idx, uint32_t count) const {
        if (count == 0) return {};
        const auto* api = CoreApi();
        if (api == nullptr || api->ir_read_args == nullptr || handle_ == nullptr) return {};
        std::vector<uint32_t> out(count);
        const uint32_t n = api->ir_read_args(handle_, begin_idx, count, out.data(), count);
        out.resize(n);
        return out;
    }
    [[nodiscard]] std::vector<uint32_t> Args(const InstInfo& inst) const {
        return Args(inst.arg_begin, inst.arg_count);
    }
    template <size_t N>
    uint32_t ArgsInto(const InstInfo& inst, std::array<uint32_t, N>& out) const noexcept {
        if (inst.arg_count == 0) return 0;
        const auto* api = CoreApi();
        if (api == nullptr || api->ir_read_args == nullptr || handle_ == nullptr) return 0;
        return api->ir_read_args(handle_, inst.arg_begin, inst.arg_count, out.data(), uint32_t(N));
    }
    [[nodiscard]] PhiInfo Phi(uint32_t ir_block, uint32_t phi_idx) const noexcept {
        BineShaderPhiInfo raw{};
        raw.result = NoValue;
        raw.var = NoVar;
        if (const auto* api = CoreApi(); api && api->ir_get_phi && handle_) {
            api->ir_get_phi(handle_, ir_block, phi_idx, &raw);
        }
        PhiInfo out{};
        out.result = raw.result;
        out.var = raw.var;
        out.type = static_cast<Type>(raw.type);
        out.uniform = raw.uniform != 0;
        out.arg_begin = raw.arg_begin;
        out.arg_count = raw.arg_count;
        return out;
    }
    [[nodiscard]] std::vector<uint32_t> Incoming(const PhiInfo& phi) const {
        return Args(phi.arg_begin, phi.arg_count);
    }
    void SetPhiIncomingAt(uint32_t ir_block, uint32_t phi_idx, uint32_t pred_slot, uint32_t val) {
        if (const auto* api = CoreApi(); api && api->ir_set_phi_incoming_at && handle_) {
            api->ir_set_phi_incoming_at(handle_, ir_block, phi_idx, pred_slot, val);
        }
    }
    [[nodiscard]] uint32_t MemCount() const noexcept {
        const auto* api = CoreApi();
        return (api && api->ir_mem_count && handle_) ? api->ir_mem_count(handle_) : 0u;
    }
    [[nodiscard]] MemInfo Mem(uint32_t idx) const noexcept {
        BineShaderMemInfo raw{};
        if (const auto* api = CoreApi(); api && api->ir_get_mem && handle_) {
            api->ir_get_mem(handle_, idx, &raw);
        }
        return MemInfo::FromAbi(raw);
    }
    [[nodiscard]] const char* MemName(uint16_t idx) const noexcept {
        const auto* api = CoreApi();
        return (api && api->ir_mem_name && handle_) ? api->ir_mem_name(handle_, idx) : "?";
    }
    void EliminateLocalBallots() {
        if (const auto* api = CoreApi(); api && api->ir_eliminate_local_ballots && handle_) {
            api->ir_eliminate_local_ballots(handle_);
        }
    }
    [[nodiscard]] uint32_t ApplyIntegerInterpolationFix() {
        const auto* api = CoreApi();
        return (api && api->ir_apply_integer_interp_fix && handle_)
                   ? api->ir_apply_integer_interp_fix(handle_)
                   : 0u;
    }
    [[nodiscard]] std::string Dump() const {
        std::string out;
        const auto* api = CoreApi();
        if (api && api->ir_dump && handle_) {
            api->ir_dump(
                handle_,
                [](void* ctx, const char* txt, uint32_t len) {
                    static_cast<std::string*>(ctx)->assign(txt, len);
                },
                &out);
        }
        return out;
    }
    [[nodiscard]] std::vector<uint32_t> BlockSuccs(uint32_t ir_block) const {
        const auto* api = CoreApi();
        if (api == nullptr || api->ir_block_succs == nullptr || handle_ == nullptr) return {};
        const uint32_t n = api->ir_block_succs(handle_, ir_block, nullptr, 0);
        std::vector<uint32_t> out(n);
        if (n > 0) api->ir_block_succs(handle_, ir_block, out.data(), n);
        return out;
    }

private:
    BineShaderIrHandle handle_ = nullptr;
    BineShaderRegisterModel reg_model_{};
    bool has_reg_model_ = false;
    bool owns_ = true;
};

using Program = IrProgram;

enum class UseKind : uint8_t {
    Inst = 0,
    Phi = 1,
    Branch = 2,
};

struct IrUse {
    UseKind kind = UseKind::Inst;
    uint32_t block = 0;
    uint32_t index = 0;
    uint32_t arg = 0;
};

class IrUses {
public:
    IrUses() = default;
    explicit IrUses(const IrProgram& ir) { Rebuild(ir); }
    ~IrUses() { Reset(); }
    IrUses(const IrUses&) = delete;
    IrUses& operator=(const IrUses&) = delete;
    IrUses(IrUses&& other) noexcept : handle_{other.handle_} { other.handle_ = nullptr; }
    IrUses& operator=(IrUses&& other) noexcept {
        if (this == &other) return *this;
        Reset();
        handle_ = other.handle_;
        other.handle_ = nullptr;
        return *this;
    }
    void Reset() noexcept {
        if (handle_ != nullptr) {
            if (const auto* api = CoreApi(); api != nullptr && api->ir_uses_destroy != nullptr) {
                api->ir_uses_destroy(handle_);
            }
            handle_ = nullptr;
        }
    }
    void Rebuild(const IrProgram& ir) {
        Reset();
        if (const auto* api = CoreApi();
            api != nullptr && api->ir_uses_build != nullptr && ir.Valid()) {
            handle_ = api->ir_uses_build(ir.Handle());
        }
    }
    [[nodiscard]] uint32_t Count(uint32_t val_id) const noexcept {
        const auto* api = CoreApi();
        return (api && api->ir_uses_count && handle_) ? api->ir_uses_count(handle_, val_id) : 0u;
    }
    [[nodiscard]] bool HasUses(uint32_t val_id) const noexcept { return Count(val_id) != 0; }
    [[nodiscard]] std::vector<IrUse> UsesOf(uint32_t val_id) const {
        const auto* api = CoreApi();
        if (api == nullptr || api->ir_uses_for_value == nullptr || handle_ == nullptr) return {};
        const uint32_t n = api->ir_uses_for_value(handle_, val_id, nullptr, 0);
        std::vector<BineShaderIrUse> raw(n);
        if (n > 0) api->ir_uses_for_value(handle_, val_id, raw.data(), n);
        std::vector<IrUse> out;
        out.reserve(n);
        for (const auto& u : raw) {
            out.push_back(IrUse{static_cast<UseKind>(u.kind), u.block, u.index, u.arg});
        }
        return out;
    }

private:
    BineShaderIrUsesHandle handle_ = nullptr;
};

[[nodiscard]] inline IrUses BuildUses(const IrProgram& ir) {
    return IrUses{ir};
}

// ---- SPIR-V Id & ModuleProxy (replaces <sirit/sirit.h> in PS4 emitters) ----
struct SpvId {
    uint32_t value = 0;
    [[nodiscard]] bool operator==(const SpvId&) const noexcept = default;
};

class SpvModuleProxy {
public:
    void Bind(const BineSpirvModuleOps* ops, BineShaderSpvModuleHandle mod) noexcept {
        ops_ = ops;
        mod_ = mod;
    }

    SpvId AddLabel(SpvId label) { return {ops_->add_label(mod_, label.value)}; }
    SpvId OpLabel() { return {ops_->op_label(mod_)}; }
    SpvId OpFunction(SpvId rt, spv::FunctionControlMask ctrl, SpvId fty) {
        return {ops_->op_function(mod_, rt.value, uint32_t(ctrl), fty.value)};
    }
    void OpFunctionEnd() { ops_->op_function_end(mod_); }
    SpvId OpFunctionParameter(SpvId rt) { return {ops_->op_function_parameter(mod_, rt.value)}; }
    SpvId AddGlobalVariable(SpvId rt, spv::StorageClass sc, SpvId init = {}) {
        return {ops_->add_global_variable(mod_, rt.value, uint32_t(sc), init.value)};
    }
    SpvId AddLocalVariable(SpvId rt, spv::StorageClass sc, SpvId init = {}) {
        return {ops_->add_local_variable(mod_, rt.value, uint32_t(sc), init.value)};
    }
    void AddCapability(spv::Capability cap) { ops_->add_capability(mod_, uint32_t(cap)); }

    SpvId Decorate(SpvId target, spv::Decoration d, std::span<const uint32_t> lits = {}) {
        return {ops_->decorate(mod_, target.value, uint32_t(d), lits.data(), uint32_t(lits.size()))};
    }
    template <typename... Ts>
    SpvId Decorate(SpvId target, spv::Decoration d, Ts... lits) {
        const std::array<uint32_t, sizeof...(Ts)> arr{uint32_t(lits)...};
        return Decorate(target, d, std::span<const uint32_t>{arr});
    }
    SpvId MemberDecorate(SpvId st, uint32_t member, spv::Decoration d,
                         std::span<const uint32_t> lits = {}) {
        return {ops_->member_decorate(mod_, st.value, member, uint32_t(d), lits.data(),
                                      uint32_t(lits.size()))};
    }
    template <typename... Ts>
    SpvId MemberDecorate(SpvId st, uint32_t member, spv::Decoration d, Ts... lits) {
        const std::array<uint32_t, sizeof...(Ts)> arr{uint32_t(lits)...};
        return MemberDecorate(st, member, d, std::span<const uint32_t>{arr});
    }
    SpvId Name(SpvId target, std::string_view name) {
        std::string z{name};
        return {ops_->name(mod_, target.value, z.c_str())};
    }
    SpvId TypeStruct(std::span<const SpvId> members = {}) {
        std::vector<uint32_t> ids(members.size());
        for (size_t i = 0; i < members.size(); ++i) ids[i] = members[i].value;
        return {ops_->type_struct(mod_, ids.data(), uint32_t(ids.size()))};
    }
    template <typename... Ts>
        requires(sizeof...(Ts) > 0 && (std::same_as<std::decay_t<Ts>, SpvId> && ...))
    SpvId TypeStruct(Ts... members) {
        const std::array<uint32_t, sizeof...(Ts)> arr{members.value...};
        return {ops_->type_struct(mod_, arr.data(), uint32_t(arr.size()))};
    }
    SpvId TypeArray(SpvId elem, SpvId len) {
        return {ops_->type_array(mod_, elem.value, len.value)};
    }
    SpvId TypeRuntimeArray(SpvId elem) {
        return {ops_->type_runtime_array(mod_, elem.value)};
    }
    SpvId TypeFunction(SpvId ret, std::span<const SpvId> args = {}) {
        std::vector<uint32_t> ids(args.size());
        for (size_t i = 0; i < args.size(); ++i) ids[i] = args[i].value;
        return {ops_->type_function(mod_, ret.value, ids.data(), uint32_t(ids.size()))};
    }
    template <typename... Ts>
        requires(sizeof...(Ts) > 0 && (std::same_as<std::decay_t<Ts>, SpvId> && ...))
    SpvId TypeFunction(SpvId ret, Ts... args) {
        const std::array<uint32_t, sizeof...(Ts)> arr{args.value...};
        return {ops_->type_function(mod_, ret.value, arr.data(), uint32_t(arr.size()))};
    }
    SpvId TypeSampler() { return {ops_->type_sampler(mod_)}; }
    SpvId ConstantComposite(SpvId rt, std::span<const SpvId> c) {
        std::vector<uint32_t> ids(c.size());
        for (size_t i = 0; i < c.size(); ++i) ids[i] = c[i].value;
        return {ops_->constant_composite(mod_, rt.value, ids.data(), uint32_t(ids.size()))};
    }
    template <typename... Ts>
        requires(sizeof...(Ts) > 0 && (std::same_as<std::decay_t<Ts>, SpvId> && ...))
    SpvId ConstantComposite(SpvId rt, Ts... c) {
        const std::array<uint32_t, sizeof...(Ts)> arr{c.value...};
        return {ops_->constant_composite(mod_, rt.value, arr.data(), uint32_t(arr.size()))};
    }

    // Control flow & memory instructions.
    SpvId OpFunctionCall(SpvId rt, SpvId fn, std::span<const SpvId> args = {}) {
        std::vector<uint32_t> w;
        w.reserve(1 + args.size());
        w.push_back(fn.value);
        for (const SpvId a : args) w.push_back(a.value);
        return EmitId(uint32_t(spv::Op::OpFunctionCall), rt, w);
    }
    template <typename... Ts>
        requires(sizeof...(Ts) > 0 && (std::same_as<std::decay_t<Ts>, SpvId> && ...))
    SpvId OpFunctionCall(SpvId rt, SpvId fn, Ts... args) {
        const std::array<uint32_t, 1 + sizeof...(Ts)> w{fn.value, args.value...};
        return EmitId(uint32_t(spv::Op::OpFunctionCall), rt, w);
    }
    void OpLoopMerge(SpvId merge, SpvId cont, spv::LoopControlMask ctrl) {
        const std::array<uint32_t, 3> w{merge.value, cont.value, uint32_t(ctrl)};
        EmitVoid(uint32_t(spv::Op::OpLoopMerge), w);
    }
    void OpSelectionMerge(SpvId merge, spv::SelectionControlMask ctrl) {
        const std::array<uint32_t, 2> w{merge.value, uint32_t(ctrl)};
        EmitVoid(uint32_t(spv::Op::OpSelectionMerge), w);
    }
    void OpBranch(SpvId target) {
        const std::array<uint32_t, 1> w{target.value};
        EmitVoid(uint32_t(spv::Op::OpBranch), w);
    }
    void OpBranchConditional(SpvId cond, SpvId t, SpvId f, uint32_t tw = 0, uint32_t fw = 0) {
        if (tw != 0 || fw != 0) {
            const std::array<uint32_t, 5> w{cond.value, t.value, f.value, tw, fw};
            EmitVoid(uint32_t(spv::Op::OpBranchConditional), w);
        } else {
            const std::array<uint32_t, 3> w{cond.value, t.value, f.value};
            EmitVoid(uint32_t(spv::Op::OpBranchConditional), w);
        }
    }
    void OpReturnValue(SpvId v) {
        const std::array<uint32_t, 1> w{v.value};
        EmitVoid(uint32_t(spv::Op::OpReturnValue), w);
    }
    SpvId OpLoad(SpvId rt, SpvId ptr) {
        const std::array<uint32_t, 1> w{ptr.value};
        return EmitId(uint32_t(spv::Op::OpLoad), rt, w);
    }
    template <typename... Ts>
    SpvId OpLoad(SpvId rt, SpvId ptr, spv::MemoryAccessMask ma, Ts... rest) {
        const std::array<uint32_t, 2 + sizeof...(Ts)> w{ptr.value, uint32_t(ma), uint32_t(rest)...};
        return EmitId(uint32_t(spv::Op::OpLoad), rt, w);
    }
    void OpStore(SpvId ptr, SpvId obj) {
        const std::array<uint32_t, 2> w{ptr.value, obj.value};
        EmitVoid(uint32_t(spv::Op::OpStore), w);
    }
    template <typename... Ts>
    void OpStore(SpvId ptr, SpvId obj, spv::MemoryAccessMask ma, Ts... rest) {
        const std::array<uint32_t, 3 + sizeof...(Ts)> w{ptr.value, obj.value, uint32_t(ma),
                                                          uint32_t(rest)...};
        EmitVoid(uint32_t(spv::Op::OpStore), w);
    }
    SpvId OpAccessChain(SpvId rt, SpvId base, std::span<const SpvId> idx = {}) {
        std::vector<uint32_t> w;
        w.reserve(1 + idx.size());
        w.push_back(base.value);
        for (const SpvId i : idx) w.push_back(i.value);
        return EmitId(uint32_t(spv::Op::OpAccessChain), rt, w);
    }
    template <typename... Ts>
        requires(sizeof...(Ts) > 0 && (std::same_as<std::decay_t<Ts>, SpvId> && ...))
    SpvId OpAccessChain(SpvId rt, SpvId base, Ts... idx) {
        const std::array<uint32_t, 1 + sizeof...(Ts)> w{base.value, idx.value...};
        return EmitId(uint32_t(spv::Op::OpAccessChain), rt, w);
    }
    template <typename... Ts>
    SpvId OpCompositeExtract(SpvId rt, SpvId comp, Ts... idx) {
        const std::array<uint32_t, 1 + sizeof...(Ts)> w{comp.value, uint32_t(idx)...};
        return EmitId(uint32_t(spv::Op::OpCompositeExtract), rt, w);
    }
    SpvId OpCompositeConstruct(SpvId rt, std::span<const SpvId> ids) {
        std::vector<uint32_t> w(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) w[i] = ids[i].value;
        return EmitId(uint32_t(spv::Op::OpCompositeConstruct), rt, w);
    }
    template <typename... Ts>
        requires(sizeof...(Ts) > 0 && (std::same_as<std::decay_t<Ts>, SpvId> && ...))
    SpvId OpCompositeConstruct(SpvId rt, Ts... ids) {
        const std::array<uint32_t, sizeof...(Ts)> w{ids.value...};
        return EmitId(uint32_t(spv::Op::OpCompositeConstruct), rt, w);
    }

    // Unary/Binary/Ternary scalar & subgroup & pack ops.
#define BINE_SPV_OP1(Method, Code) \
    SpvId Method(SpvId rt, SpvId a) { \
        const std::array<uint32_t, 1> w{a.value}; \
        return EmitId(uint32_t(Code), rt, w); \
    }
#define BINE_SPV_OP2(Method, Code) \
    SpvId Method(SpvId rt, SpvId a, SpvId b) { \
        const std::array<uint32_t, 2> w{a.value, b.value}; \
        return EmitId(uint32_t(Code), rt, w); \
    }
#define BINE_SPV_OP3(Method, Code) \
    SpvId Method(SpvId rt, SpvId a, SpvId b, SpvId c) { \
        const std::array<uint32_t, 3> w{a.value, b.value, c.value}; \
        return EmitId(uint32_t(Code), rt, w); \
    }
#define BINE_SPV_OP4(Method, Code) \
    SpvId Method(SpvId rt, SpvId a, SpvId b, SpvId c, SpvId d) { \
        const std::array<uint32_t, 4> w{a.value, b.value, c.value, d.value}; \
        return EmitId(uint32_t(Code), rt, w); \
    }

    BINE_SPV_OP2(OpLogicalOr, spv::Op::OpLogicalOr)
    BINE_SPV_OP2(OpLogicalAnd, spv::Op::OpLogicalAnd)
    BINE_SPV_OP1(OpLogicalNot, spv::Op::OpLogicalNot)
    BINE_SPV_OP3(OpSelect, spv::Op::OpSelect)
    BINE_SPV_OP2(OpIEqual, spv::Op::OpIEqual)
    BINE_SPV_OP2(OpINotEqual, spv::Op::OpINotEqual)
    BINE_SPV_OP2(OpUGreaterThan, spv::Op::OpUGreaterThan)
    BINE_SPV_OP2(OpUGreaterThanEqual, spv::Op::OpUGreaterThanEqual)
    BINE_SPV_OP2(OpULessThan, spv::Op::OpULessThan)
    BINE_SPV_OP2(OpULessThanEqual, spv::Op::OpULessThanEqual)
    BINE_SPV_OP1(OpConvertFToU, spv::Op::OpConvertFToU)
    BINE_SPV_OP1(OpConvertFToS, spv::Op::OpConvertFToS)
    BINE_SPV_OP1(OpConvertSToF, spv::Op::OpConvertSToF)
    BINE_SPV_OP1(OpConvertUToF, spv::Op::OpConvertUToF)
    BINE_SPV_OP1(OpConvertUToPtr, spv::Op::OpConvertUToPtr)
    BINE_SPV_OP1(OpUConvert, spv::Op::OpUConvert)
    BINE_SPV_OP1(OpBitcast, spv::Op::OpBitcast)
    BINE_SPV_OP2(OpShiftRightLogical, spv::Op::OpShiftRightLogical)
    BINE_SPV_OP2(OpShiftRightArithmetic, spv::Op::OpShiftRightArithmetic)
    BINE_SPV_OP2(OpShiftLeftLogical, spv::Op::OpShiftLeftLogical)
    BINE_SPV_OP2(OpBitwiseOr, spv::Op::OpBitwiseOr)
    BINE_SPV_OP2(OpBitwiseXor, spv::Op::OpBitwiseXor)
    BINE_SPV_OP2(OpBitwiseAnd, spv::Op::OpBitwiseAnd)
    BINE_SPV_OP4(OpBitFieldInsert, spv::Op::OpBitFieldInsert)
    BINE_SPV_OP3(OpBitFieldSExtract, spv::Op::OpBitFieldSExtract)
    BINE_SPV_OP3(OpBitFieldUExtract, spv::Op::OpBitFieldUExtract)
    BINE_SPV_OP1(OpBitCount, spv::Op::OpBitCount)
    BINE_SPV_OP2(OpIAdd, spv::Op::OpIAdd)
    BINE_SPV_OP2(OpISub, spv::Op::OpISub)
    BINE_SPV_OP2(OpIMul, spv::Op::OpIMul)
    BINE_SPV_OP2(OpFMul, spv::Op::OpFMul)
    BINE_SPV_OP2(OpSMulExtended, spv::Op::OpSMulExtended)
    BINE_SPV_OP2(OpUMulExtended, spv::Op::OpUMulExtended)
    BINE_SPV_OP2(OpUDiv, spv::Op::OpUDiv)
    BINE_SPV_OP2(OpFDiv, spv::Op::OpFDiv)
    BINE_SPV_OP2(OpUMod, spv::Op::OpUMod)
    BINE_SPV_OP1(OpRoundEven, BINE_SPV_EXT_ROUND_EVEN)
    BINE_SPV_OP2(OpFMax, BINE_SPV_EXT_FMAX)
    BINE_SPV_OP3(OpFClamp, BINE_SPV_EXT_FCLAMP)
    BINE_SPV_OP1(OpPackHalf2x16, BINE_SPV_EXT_PACK_HALF_2X16)
    BINE_SPV_OP1(OpUnpackHalf2x16, BINE_SPV_EXT_UNPACK_HALF_2X16)
    BINE_SPV_OP1(OpPackUnorm2x16, BINE_SPV_EXT_PACK_UNORM_2X16)
    BINE_SPV_OP1(OpUnpackUnorm2x16, BINE_SPV_EXT_UNPACK_UNORM_2X16)
    BINE_SPV_OP1(OpPackSnorm2x16, BINE_SPV_EXT_PACK_SNORM_2X16)
    BINE_SPV_OP1(OpUnpackSnorm2x16, BINE_SPV_EXT_UNPACK_SNORM_2X16)
    BINE_SPV_OP1(OpPackUnorm4x8, BINE_SPV_EXT_PACK_UNORM_4X8)
    BINE_SPV_OP1(OpUnpackUnorm4x8, BINE_SPV_EXT_UNPACK_UNORM_4X8)
    BINE_SPV_OP1(OpPackSnorm4x8, BINE_SPV_EXT_PACK_SNORM_4X8)
    BINE_SPV_OP1(OpUnpackSnorm4x8, BINE_SPV_EXT_UNPACK_SNORM_4X8)
    BINE_SPV_OP1(OpFindILsb, BINE_SPV_EXT_FIND_I_LSB)
    BINE_SPV_OP1(OpInterpolateAtCentroid, BINE_SPV_EXT_INTERPOLATE_AT_CENTROID)
    BINE_SPV_OP2(OpInterpolateAtSample, BINE_SPV_EXT_INTERPOLATE_AT_SAMPLE)
    BINE_SPV_OP2(OpGroupNonUniformBroadcastFirst, spv::Op::OpGroupNonUniformBroadcastFirst)
    BINE_SPV_OP3(OpGroupNonUniformShuffle, spv::Op::OpGroupNonUniformShuffle)
    BINE_SPV_OP2(OpGroupNonUniformBallot, spv::Op::OpGroupNonUniformBallot)
    BINE_SPV_OP3(OpAtomicIIncrement, spv::Op::OpAtomicIIncrement)
    BINE_SPV_OP3(OpAtomicIDecrement, spv::Op::OpAtomicIDecrement)
    BINE_SPV_OP4(OpAtomicExchange, spv::Op::OpAtomicExchange)
    BINE_SPV_OP4(OpAtomicIAdd, spv::Op::OpAtomicIAdd)
    BINE_SPV_OP4(OpAtomicISub, spv::Op::OpAtomicISub)
    BINE_SPV_OP4(OpAtomicSMin, spv::Op::OpAtomicSMin)
    BINE_SPV_OP4(OpAtomicUMin, spv::Op::OpAtomicUMin)
    BINE_SPV_OP4(OpAtomicSMax, spv::Op::OpAtomicSMax)
    BINE_SPV_OP4(OpAtomicUMax, spv::Op::OpAtomicUMax)
    BINE_SPV_OP4(OpAtomicAnd, spv::Op::OpAtomicAnd)
    BINE_SPV_OP4(OpAtomicOr, spv::Op::OpAtomicOr)
    BINE_SPV_OP4(OpAtomicXor, spv::Op::OpAtomicXor)

#undef BINE_SPV_OP1
#undef BINE_SPV_OP2
#undef BINE_SPV_OP3
#undef BINE_SPV_OP4

    template <typename... Ts>
        requires(sizeof...(Ts) >= 2 && (std::same_as<std::decay_t<Ts>, SpvId> && ...))
    SpvId OpPhi(SpvId rt, Ts... pairs) {
        const std::array<uint32_t, sizeof...(Ts)> w{pairs.value...};
        return EmitId(uint32_t(spv::Op::OpPhi), rt, w);
    }
    SpvId OpAtomicCompareExchange(SpvId rt, SpvId ptr, SpvId scope, SpvId eq_sem,
                                  SpvId uneq_sem, SpvId val, SpvId cmp) {
        const std::array<uint32_t, 6> w{ptr.value, scope.value, eq_sem.value,
                                        uneq_sem.value, val.value, cmp.value};
        return EmitId(uint32_t(spv::Op::OpAtomicCompareExchange), rt, w);
    }
    SpvId OpGroupNonUniformBallotBitCount(SpvId rt, SpvId scope, spv::GroupOperation gop,
                                          SpvId val) {
        const std::array<uint32_t, 3> w{scope.value, uint32_t(gop), val.value};
        return EmitId(uint32_t(spv::Op::OpGroupNonUniformBallotBitCount), rt, w);
    }

private:
    SpvId EmitId(uint32_t spv_op, SpvId rt, std::span<const uint32_t> words) {
        return {ops_->emit_op_id(mod_, spv_op, rt.value, words.data(), uint32_t(words.size()))};
    }
    void EmitVoid(uint32_t spv_op, std::span<const uint32_t> words) {
        ops_->emit_op_void(mod_, spv_op, words.data(), uint32_t(words.size()));
    }

    const BineSpirvModuleOps* ops_ = nullptr;
    BineShaderSpvModuleHandle mod_ = nullptr;
};

// ---- MotionPlan & UpscaleHints C++ mirrors over C99 ABI structs ----
enum class CameraLayout : uint8_t {
    None = 0,
    View3x4Projection4x4 = 1,
    ViewProjection4x4 = 2,
};

[[nodiscard]] inline const char* CameraLayoutName(CameraLayout layout) noexcept {
    switch (layout) {
    case CameraLayout::None: return "none";
    case CameraLayout::View3x4Projection4x4: return "view3x4+proj4x4";
    case CameraLayout::ViewProjection4x4: return "viewproj4x4";
    }
    return "?";
}

struct MotionPlan {
    CameraLayout camera_layout = CameraLayout::None;
    uint32_t camera_slot = NoSlot;
    uint32_t camera_offset = 0;
    uint32_t projection_slot = NoSlot;
    uint32_t projection_offset = 0;

    bool has_bone_palette = false;
    uint32_t bone_slot = NoSlot;
    uint32_t bone_offset = 0;
    uint32_t bone_stride = 0;

    bool has_instance_matrix = false;
    uint32_t instance_slot = NoSlot;
    uint32_t instance_offset = 0;
    uint32_t instance_stride = 0;
    bool instance_4x4 = false;

    bool has_procedural_vertex_offset = false;

    [[nodiscard]] bool Valid() const noexcept {
        return camera_layout != CameraLayout::None && camera_slot != NoSlot;
    }

    [[nodiscard]] static MotionPlan FromAbi(const BineShaderMotionPlan& src) noexcept {
        MotionPlan d{};
        d.camera_layout = static_cast<CameraLayout>(src.camera_layout);
        d.camera_slot = src.camera_slot;
        d.camera_offset = src.camera_offset;
        d.projection_slot = src.projection_slot;
        d.projection_offset = src.projection_offset;
        d.has_bone_palette = src.has_bone_palette != 0;
        d.bone_slot = src.bone_slot;
        d.bone_offset = src.bone_offset;
        d.bone_stride = src.bone_stride;
        d.has_instance_matrix = src.has_instance_matrix != 0;
        d.instance_slot = src.instance_slot;
        d.instance_offset = src.instance_offset;
        d.instance_stride = src.instance_stride;
        d.instance_4x4 = src.instance_4x4 != 0;
        d.has_procedural_vertex_offset = src.has_procedural_vertex_offset != 0;
        return d;
    }

    [[nodiscard]] BineShaderMotionPlan ToAbi() const noexcept {
        BineShaderMotionPlan d{};
        d.camera_layout = static_cast<uint8_t>(camera_layout);
        d.has_bone_palette = has_bone_palette ? 1u : 0u;
        d.has_instance_matrix = has_instance_matrix ? 1u : 0u;
        d.instance_4x4 = instance_4x4 ? 1u : 0u;
        d.has_procedural_vertex_offset = has_procedural_vertex_offset ? 1u : 0u;
        d.camera_slot = camera_slot;
        d.camera_offset = camera_offset;
        d.projection_slot = projection_slot;
        d.projection_offset = projection_offset;
        d.bone_slot = bone_slot;
        d.bone_offset = bone_offset;
        d.bone_stride = bone_stride;
        d.instance_slot = instance_slot;
        d.instance_offset = instance_offset;
        d.instance_stride = instance_stride;
        return d;
    }

    [[nodiscard]] bool operator==(const MotionPlan&) const noexcept = default;
};

enum class VsRole : uint8_t {
    Unknown = 0,
    Scene3D = 1,
    Skybox = 2,
    FullscreenPass = 3,
    Ui2D = 4,
};

enum class PsMaterialClass : uint8_t {
    Opaque = 0,
    AlphaTest = 1,
    TranslucentOrRefractive = 2,
};

inline constexpr uint32_t UpscaleHintSlots = 128u;

[[nodiscard]] inline const char* VsRoleName(VsRole role) noexcept {
    switch (role) {
    case VsRole::Scene3D: return "Scene3D";
    case VsRole::Skybox: return "Skybox";
    case VsRole::FullscreenPass: return "FullscreenPass";
    case VsRole::Ui2D: return "Ui2D";
    default: return "Unknown";
    }
}

[[nodiscard]] inline const char* PsMaterialClassName(PsMaterialClass cls) noexcept {
    switch (cls) {
    case PsMaterialClass::AlphaTest: return "AlphaTest";
    case PsMaterialClass::TranslucentOrRefractive: return "TranslucentOrRefractive";
    default: return "Opaque";
    }
}

struct UpscaleHints {
    VsRole vs_role = VsRole::Unknown;
    PsMaterialClass ps_class = PsMaterialClass::Opaque;
    uint8_t screen_sampling = 0;
    std::array<uint8_t, 5> reserved{};
    std::array<uint64_t, 2> surface_uv_mask{};
    std::array<uint64_t, 2> sampler_surface_mask{};

    [[nodiscard]] bool SurfaceImage(uint32_t slot) const noexcept {
        return slot < UpscaleHintSlots && ((surface_uv_mask[slot >> 6] >> (slot & 63)) & 1) != 0;
    }
    [[nodiscard]] bool SurfaceSampler(uint32_t slot) const noexcept {
        return slot >= UpscaleHintSlots ||
               ((sampler_surface_mask[slot >> 6] >> (slot & 63)) & 1) != 0;
    }
    [[nodiscard]] static UpscaleHints FromAbi(const BineShaderUpscaleHints& src) noexcept {
        UpscaleHints d{};
        d.vs_role = static_cast<VsRole>(src.vs_role);
        d.ps_class = static_cast<PsMaterialClass>(src.ps_class);
        d.screen_sampling = src.screen_sampling;
        d.surface_uv_mask = {src.surface_uv_mask[0], src.surface_uv_mask[1]};
        d.sampler_surface_mask = {src.sampler_surface_mask[0], src.sampler_surface_mask[1]};
        return d;
    }
    [[nodiscard]] BineShaderUpscaleHints ToAbi() const noexcept {
        BineShaderUpscaleHints d{};
        d.vs_role = static_cast<uint8_t>(vs_role);
        d.ps_class = static_cast<uint8_t>(ps_class);
        d.screen_sampling = screen_sampling;
        d.surface_uv_mask[0] = surface_uv_mask[0];
        d.surface_uv_mask[1] = surface_uv_mask[1];
        d.sampler_surface_mask[0] = sampler_surface_mask[0];
        d.sampler_surface_mask[1] = sampler_surface_mask[1];
        return d;
    }
    [[nodiscard]] bool operator==(const UpscaleHints&) const noexcept = default;
};

[[nodiscard]] inline MotionPlan AnalyzeMotionPlanAbi(
    const IrProgram& ir, std::span<const BineShaderResourceBinding> resources,
    std::span<const uint32_t> node_slots, uint32_t pos0_export_target = 12u) {
    const auto* api = CoreApi();
    if (api == nullptr || api->analyze_motion_plan == nullptr || !ir.Valid()) return {};
    BineShaderMotionPlan raw{};
    api->analyze_motion_plan(ir.Handle(), resources.data(), uint32_t(resources.size()),
                             node_slots.data(), uint32_t(node_slots.size()), pos0_export_target,
                             &raw);
    return MotionPlan::FromAbi(raw);
}

[[nodiscard]] inline UpscaleHints AnalyzeUpscaleAbi(
    const IrProgram& ir, std::span<const BineShaderResourceBinding> resources,
    std::span<const uint32_t> node_slots, std::span<const uint32_t> node_sampler_slots,
    const BineShaderStageInterface& stage_iface) {
    const auto* api = CoreApi();
    if (api == nullptr || api->analyze_upscale == nullptr || !ir.Valid()) return {};
    BineShaderUpscaleHints raw{};
    api->analyze_upscale(ir.Handle(), resources.data(), uint32_t(resources.size()),
                         node_slots.data(), uint32_t(node_slots.size()), node_sampler_slots.data(),
                         uint32_t(node_sampler_slots.size()), &stage_iface, &raw);
    return UpscaleHints::FromAbi(raw);
}

// ---- Basic types & Core descriptor enums matching GcnV2::Core / GcnV2::Spirv::Basic ----
enum class Basic : uint8_t {
    Bool = 0,
    U8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    F32,
    F64,
};

enum class CoreShaderStage : uint8_t {
    Vertex = BINE_SHADER_STAGE_VERTEX,
    Fragment = BINE_SHADER_STAGE_FRAGMENT,
    Compute = BINE_SHADER_STAGE_COMPUTE,
    Geometry = BINE_SHADER_STAGE_GEOMETRY,
    TessControl = BINE_SHADER_STAGE_TESS_CONTROL,
    TessEval = BINE_SHADER_STAGE_TESS_EVAL,
};

enum class CoreInterpMode : uint8_t {
    Smooth = 0,
    NoPerspective = 1,
    Flat = 2,
    PerVertex = 3,
};

enum class CoreInterpLocation : uint8_t {
    Center = 0,
    None = 0,
    Centroid = 1,
    Sample = 2,
};

enum class CoreNumericClass : uint8_t {
    Float = 0,
    Sint = 1,
    Uint = 2,
};

enum class CoreComponentSwizzle : uint8_t {
    Zero = 0,
    One = 1,
    Red = 4,
    Green = 5,
    Blue = 6,
    Alpha = 7,
};

enum class CoreNumberConversion : uint32_t {
    None = 0,
    UintToUscaled = 1,
    SintToSscaled = 2,
    UnormToUbnorm = 3,
    Sint8ToSnormNz = 4,
    Sint16ToSnormNz = 5,
    Uint32ToUnorm = 6,
    SrgbToNorm = 7,
};

enum class CoreImageDim : uint8_t {
    Dim1D = 0,
    Dim2D = 1,
    Dim3D = 2,
};

enum class CoreSampleClass : uint8_t {
    Float = 0,
    UInt = 1,
    SInt = 2,
};

enum class CoreImageFormatClass : uint8_t {
    Unknown = 0,
    R32Uint = 1,
    R32Sint = 2,
    R32Float = 3,
};

enum class CoreSystemValueKind : uint8_t {
    None = 0,
    Position,
    FragCoord,
    FrontFacing,
    InvocationId,
    VertexId,
    InstanceId,
    PrimitiveId,
    TessCoord,
    PointSize,
    Layer,
    ViewportIndex,
    ClipDistance,
    CullDistance,
    SampleId,
    SampleMask,
    LocalInvocationId,
    WorkgroupId,
    LocalInvocationIndex,
    SubgroupLane,
    BaseVertex,
    BaseInstance,
    Ancillary,
};

enum class CoreExportOutputKind : uint8_t {
    None = 0,
    PointSize,
    Layer,
    ViewportIndex,
    ClipDistance,
    CullDistance,
};

enum class CoreTessPrimitive : uint8_t { Isoline = 0, Triangle = 1, Quad = 2 };
enum class CoreTessSpacing : uint8_t { Equal = 0, FractionalOdd = 1, FractionalEven = 2 };
enum class CoreTessWinding : uint8_t { Ccw = 0, Cw = 1 };
enum class CoreGeomInputPrim : uint8_t {
    Points = 0,
    Lines = 1,
    LinesAdjacency = 2,
    Triangles = 3,
    TrianglesAdjacency = 4,
};
enum class CoreGeomOutputPrim : uint8_t { Points = 0, LineStrip = 1, TriangleStrip = 2 };
enum class CoreBarycentricExt : uint8_t { None = 0, Amd = 1, Khr = 2 };

class SpvBuilderProxy {
public:
    SpvBuilderProxy() = default;
    SpvBuilderProxy(const BineShaderCoreApi* api, BineShaderSpvBuilderHandle h) noexcept
        : ops_{api != nullptr ? api->spv_builder_ops : nullptr},
          mod_ops_{api != nullptr ? api->spv_module_ops : nullptr}, b_{h} {}

    void BindModule(SpvModuleProxy& mod) const noexcept {
        if (ops_ != nullptr && ops_->get_module != nullptr && mod_ops_ != nullptr && b_ != nullptr) {
            mod.Bind(mod_ops_, ops_->get_module(b_));
        }
    }
    [[nodiscard]] bool Valid() const noexcept { return ops_ != nullptr && b_ != nullptr; }

    [[nodiscard]] SpvId CurrentLabel() const { return {ops_->current_label(b_)}; }
    void AddLabel(SpvId label) { ops_->add_label(b_, label.value); }
    void AddInterface(SpvId var) { ops_->add_interface(b_, var.value); }
    bool Fail(std::string reason, std::string detail = {}) {
        return ops_->fail(b_, reason.c_str(), detail.c_str()) != 0;
    }
    [[nodiscard]] bool HasFailed() const noexcept { return ops_->has_failed(b_) != 0; }
    [[nodiscard]] uint32_t CurrentBlock() const noexcept { return ops_->current_block(b_); }
    void SetBlockExitLabel(uint32_t ir_block, SpvId label) {
        ops_->set_block_exit_label(b_, ir_block, label.value);
    }
    void SetEntryLabel(SpvId label) noexcept { ops_->set_entry_label(b_, label.value); }
    [[nodiscard]] uint64_t LabelEpoch() const noexcept { return ops_->label_epoch(b_); }
    [[nodiscard]] SpvId PushDataVar() const noexcept { return {ops_->push_data_var(b_)}; }
    void SetPushDataVar(SpvId id) noexcept { ops_->set_push_data_var(b_, id.value); }

    SpvId T(Basic basic) { return {ops_->basic_type(b_, uint32_t(basic))}; }
    SpvId Vec(SpvId component, uint32_t count) { return {ops_->vec_type(b_, component.value, count)}; }
    SpvId Ptr(spv::StorageClass storage, SpvId type) {
        return {ops_->ptr_type(b_, uint32_t(storage), type.value)};
    }
    SpvId TypeOf(Type type) { return {ops_->type_of(b_, uint32_t(type))}; }
    SpvId Undef(SpvId type) { return {ops_->undef(b_, type.value)}; }
    SpvId ConstInt(SpvId type, uint64_t bits) { return {ops_->const_int(b_, type.value, bits)}; }
    SpvId ConstU32(uint32_t v) { return {ops_->const_u32(b_, v)}; }
    SpvId ConstU64(uint64_t v) { return {ops_->const_u64(b_, v)}; }
    SpvId ConstBool(bool v) { return {ops_->const_bool(b_, v ? 1 : 0)}; }
    SpvId ConstF32(float v) { return {ops_->const_f32(b_, v)}; }
    SpvId AddU32(SpvId l, SpvId r) { return {ops_->add_u32(b_, l.value, r.value)}; }
    SpvId MulU32(SpvId l, SpvId r) { return {ops_->mul_u32(b_, l.value, r.value)}; }
    bool WordConstant(SpvId v, uint32_t& bits) const {
        return ops_->word_constant(b_, v.value, &bits) != 0;
    }
    bool ConstantOf(SpvId v, uint64_t& bits, uint32_t& width) const {
        return ops_->constant_of(b_, v.value, &bits, &width) != 0;
    }
    SpvId As(SpvId v, SpvId ty) { return {ops_->as(b_, v.value, ty.value)}; }
    SpvId NoteType(SpvId v, SpvId ty) { return {ops_->note_type(b_, v.value, ty.value)}; }
    SpvId SpvTypeOf(SpvId v) const { return {ops_->spv_type_of(b_, v.value)}; }
    SpvId AsU32(SpvId v) { return {ops_->as_u32(b_, v.value)}; }
    SpvId AsI32(SpvId v) { return {ops_->as_i32(b_, v.value)}; }
    SpvId AsU64(SpvId v) { return {ops_->as_u64(b_, v.value)}; }
    SpvId AsF32(SpvId v) { return {ops_->as_f32(b_, v.value)}; }
    SpvId BoolToU32(SpvId v) { return {ops_->bool_to_u32(b_, v.value)}; }
    SpvId U32ToBool(SpvId v) { return {ops_->u32_to_bool(b_, v.value)}; }
    SpvId Value(uint32_t id) { return {ops_->value(b_, id)}; }
    SpvId ValueOrUndef(uint32_t id) { return {ops_->value_or_undef(b_, id)}; }
    void SetValue(uint32_t id, SpvId spv, SpvId ty) {
        ops_->set_value(b_, id, spv.value, ty.value);
    }
    [[nodiscard]] bool ValueReady(uint32_t id) const noexcept {
        return ops_->value_ready(b_, id) != 0;
    }
    [[nodiscard]] SpvId CachedValue(uint32_t id) const noexcept { return {ops_->cached_value(b_, id)}; }
    [[nodiscard]] bool EntryReachesLiveInst(uint32_t entry_id) const noexcept {
        return ops_->entry_reaches_live_inst(b_, entry_id) != 0;
    }
    [[nodiscard]] uint32_t MemSlot(const InstInfo& inst) const noexcept {
        return ops_->mem_slot(b_, inst.imm);
    }
    [[nodiscard]] std::vector<uint32_t> MemResults(uint32_t mem_index) {
        const uint32_t n = ops_->mem_results(b_, mem_index, nullptr, 0);
        std::vector<uint32_t> out(n);
        if (n > 0) ops_->mem_results(b_, mem_index, out.data(), n);
        return out;
    }
    [[nodiscard]] bool EmitScalarLoad(const InstInfo& inst, const MemInfo& mem) {
        const auto ci = inst.ToAbi();
        const auto cm = mem.ToAbi();
        return ops_->emit_scalar_load(b_, &ci, &cm) != 0;
    }
    SpvId LoadWord(const InstInfo& inst, const MemInfo& mem, SpvId byte_addr) {
        const auto ci = inst.ToAbi();
        const auto cm = mem.ToAbi();
        return {ops_->load_word(b_, &ci, &cm, byte_addr.value)};
    }
    SpvId BufferAddress(const InstInfo& inst, const MemInfo& mem) {
        const auto ci = inst.ToAbi();
        const auto cm = mem.ToAbi();
        return {ops_->buffer_address(b_, &ci, &cm)};
    }
    SpvId NodeBufferOffset(const InstInfo& inst) {
        const auto ci = inst.ToAbi();
        return {ops_->node_buffer_offset(b_, &ci)};
    }
    SpvId LoadSubDword(const InstInfo& inst, const MemInfo& mem, SpvId byte_addr, uint32_t bytes) {
        const auto ci = inst.ToAbi();
        const auto cm = mem.ToAbi();
        return {ops_->load_sub_dword(b_, &ci, &cm, byte_addr.value, bytes)};
    }
    [[nodiscard]] bool StoreBufferDword(const InstInfo& inst, const MemInfo& mem, SpvId byte_addr,
                                        SpvId val) {
        const auto ci = inst.ToAbi();
        const auto cm = mem.ToAbi();
        return ops_->store_buffer_dword(b_, &ci, &cm, byte_addr.value, val.value) != 0;
    }
    [[nodiscard]] bool StoreSubDword(const InstInfo& inst, const MemInfo& mem, SpvId byte_addr,
                                     uint32_t bytes, SpvId val) {
        const auto ci = inst.ToAbi();
        const auto cm = mem.ToAbi();
        return ops_->store_sub_dword(b_, &ci, &cm, byte_addr.value, bytes, val.value) != 0;
    }
    [[nodiscard]] bool BeginExecGuard(const InstInfo& inst, const MemInfo& mem, SpvId& merge,
                                      SpvId* body = nullptr, SpvId* from = nullptr) {
        const auto ci = inst.ToAbi();
        const auto cm = mem.ToAbi();
        uint32_t m = 0, bo = 0, fr = 0;
        const int ok = ops_->begin_exec_guard(b_, &ci, &cm, &m, body ? &bo : nullptr,
                                              from ? &fr : nullptr);
        merge = {m};
        if (body) *body = {bo};
        if (from) *from = {fr};
        return ok != 0;
    }
    [[nodiscard]] bool BeginStoreGuard(const InstInfo& inst, const MemInfo& mem, SpvId extra_cond,
                                       SpvId& merge, SpvId* body = nullptr, SpvId* from = nullptr) {
        const auto ci = inst.ToAbi();
        const auto cm = mem.ToAbi();
        uint32_t m = 0, bo = 0, fr = 0;
        const int ok = ops_->begin_store_guard(b_, &ci, &cm, extra_cond.value, &m,
                                               body ? &bo : nullptr, from ? &fr : nullptr);
        merge = {m};
        if (body) *body = {bo};
        if (from) *from = {fr};
        return ok != 0;
    }
    void EndExecGuard(SpvId merge) { ops_->end_exec_guard(b_, merge.value); }
    SpvId EndExecGuardValue(SpvId merge, SpvId body, SpvId from, SpvId val) {
        return {ops_->end_exec_guard_value(b_, merge.value, body.value, from.value, val.value)};
    }
    SpvId ReadComponentConversion(SpvId v, CoreNumberConversion conv) {
        return {ops_->read_component_conversion(b_, v.value, uint32_t(conv))};
    }
    SpvId WriteComponentConversion(SpvId v, CoreNumberConversion conv) {
        return {ops_->write_component_conversion(b_, v.value, uint32_t(conv))};
    }
    SpvId UfloatToF32(uint32_t mbits, SpvId bits) {
        return {ops_->ufloat_to_f32(b_, mbits, bits.value)};
    }
    SpvId F32ToUfloat(uint32_t mbits, SpvId v) {
        return {ops_->f32_to_ufloat(b_, mbits, v.value)};
    }
    SpvId BufferStruct() { return {ops_->buffer_struct(b_)}; }
    SpvId BufferVar(uint32_t slot) { return {ops_->buffer_var(b_, slot)}; }
    SpvId ConstantVar(uint32_t root) { return {ops_->constant_var(b_, root)}; }
    SpvId UserDataWord(uint32_t idx) { return {ops_->user_data_word(b_, idx)}; }
    SpvId FallbackImage(uint32_t root) { return {ops_->fallback_image(b_, root)}; }
    SpvId FallbackSampler(uint32_t root) { return {ops_->fallback_sampler(b_, root)}; }
    uint32_t DescriptorRoot(const InstInfo& inst, const MemInfo& mem) {
        const auto ci = inst.ToAbi();
        const auto cm = mem.ToAbi();
        return ops_->descriptor_root(b_, &ci, &cm);
    }
    SpvId BindlessImageArray(uint32_t cls, SpvId elem) {
        return {ops_->bindless_image_array(b_, cls, elem.value)};
    }
    SpvId BindlessSamplerArray(SpvId elem) { return {ops_->bindless_sampler_array(b_, elem.value)}; }
    SpvId ResourceImageType(uint32_t slot) { return {ops_->resource_image_type(b_, slot)}; }
    SpvId VertexBuiltin(spv::BuiltIn bi) { return {ops_->vertex_builtin(b_, uint32_t(bi))}; }
    SpvId FragmentBuiltin(spv::BuiltIn bi, SpvId ty) {
        return {ops_->fragment_builtin(b_, uint32_t(bi), ty.value)};
    }
    SpvId FragCoordComponent(uint32_t comp) { return {ops_->frag_coord_component(b_, comp)}; }
    SpvId ComputeBuiltin(spv::BuiltIn bi, uint32_t comp) {
        return {ops_->compute_builtin(b_, uint32_t(bi), comp)};
    }
    SpvId PositionOutput() { return {ops_->position_output(b_)}; }
    SpvId VertexOutput(uint32_t loc) { return {ops_->vertex_output(b_, loc)}; }
    SpvId VertexAttributeComponentByIndex(uint32_t input_idx, uint32_t comp) {
        return {ops_->vertex_attribute_component(b_, input_idx, comp)};
    }
    void WriteComponent(SpvId var, uint32_t comp, SpvId val) {
        ops_->write_component(b_, var.value, comp, val.value);
    }
    void WriteScalar(SpvId var, SpvId val) { ops_->write_scalar(b_, var.value, val.value); }
    SpvId TessCoordVar() { return {ops_->tess_coord_var(b_)}; }
    SpvId TessPrimitiveIdVar() { return {ops_->tess_primitive_id_var(b_)}; }
    SpvId TessInvocationIdVar() { return {ops_->tess_invocation_id_var(b_)}; }
    SpvId TessInputVar() { return {ops_->tess_input_var(b_)}; }
    SpvId TessOutputVar() { return {ops_->tess_output_var(b_)}; }
    SpvId TessPatchVar(uint32_t attr, bool output) {
        return {ops_->tess_patch_var(b_, attr, output ? 1 : 0)};
    }
    SpvId TessLevelOuterVar() { return {ops_->tess_level_outer_var(b_)}; }
    SpvId TessLevelInnerVar() { return {ops_->tess_level_inner_var(b_)}; }
    SpvId GeometryInputComponent(uint32_t loc, SpvId vtx, uint32_t comp) {
        return {ops_->geometry_input_component(b_, loc, vtx.value, comp)};
    }
    SpvId GeometryPosition(SpvId vtx, uint32_t comp) {
        return {ops_->geometry_position(b_, vtx.value, comp)};
    }
    [[nodiscard]] bool SplitComputeWave() const { return ops_->split_compute_wave(b_) != 0; }
    SpvId SubgroupLane() { return {ops_->subgroup_lane(b_)}; }
    SpvId BallotMask(SpvId pred) { return {ops_->ballot_mask(b_, pred.value)}; }
    SpvId WaveShuffle(SpvId v, SpvId lane) { return {ops_->wave_shuffle(b_, v.value, lane.value)}; }
    SpvId WaveBallot(SpvId pred) { return {ops_->wave_ballot(b_, pred.value)}; }
    SpvId LaneBit(uint32_t mv) { return {ops_->lane_bit(b_, mv)}; }

private:
    const BineSpirvBuilderOps* ops_ = nullptr;
    const BineSpirvModuleOps* mod_ops_ = nullptr;
    BineShaderSpvBuilderHandle b_ = nullptr;
};

[[nodiscard]] inline std::vector<uint32_t> EmitAuxTessWords(uint8_t aux_kind,
                                                            std::span<const uint32_t> param_locs) {
    std::vector<uint32_t> out;
    const auto* api = CoreApi();
    if (api == nullptr || api->spv_emit_aux_tess == nullptr) return out;
    api->spv_emit_aux_tess(
        aux_kind, param_locs.data(), uint32_t(param_locs.size()),
        [](void* ctx, const uint32_t* words, uint32_t count) {
            static_cast<std::vector<uint32_t>*>(ctx)->assign(words, words + count);
        },
        &out);
    return out;
}

[[nodiscard]] inline std::vector<uint32_t> EmitDiscardWords(
    std::span<const std::pair<uint8_t, uint8_t>> clip_components) {
    std::vector<uint8_t> locs;
    std::vector<uint8_t> comps;
    locs.reserve(clip_components.size());
    comps.reserve(clip_components.size());
    for (const auto& [l, c] : clip_components) {
        locs.push_back(l);
        comps.push_back(c);
    }
    std::vector<uint32_t> out;
    const auto* api = CoreApi();
    if (api == nullptr || api->spv_emit_discard_fragment == nullptr) return out;
    api->spv_emit_discard_fragment(
        locs.data(), comps.data(), uint32_t(clip_components.size()),
        [](void* ctx, const uint32_t* words, uint32_t count) {
            static_cast<std::vector<uint32_t>*>(ctx)->assign(words, words + count);
        },
        &out);
    return out;
}

} // namespace GcnV2::Ps4Abi
