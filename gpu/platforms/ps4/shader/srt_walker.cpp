// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The SRT walker code arena: walkers are compiled to x86 once per shader and copied (or, for the
// v1 pass, emitted) here; a load from unmapped guest memory faults and the handler supplies zero
// for that invocation. Kept out of shader/ir so the v2 front end does not depend on the v1 passes.
#include <atomic>
#include <mutex>

#include "common/arch.h"
#include "common/assert.h"
#include "common/decoder.h"
#include "common/logging/log.h"
#include "common/signal_context.h"
#include "core/signals.h"
#include "shader/srt_walker.h"

#ifdef ARCH_X86_64

#include <xbyak/xbyak.h>

namespace Shader {

namespace {

/// All walkers live in one executable buffer. Published instructions are immutable.
struct WalkerCode {
    std::mutex mutex;
    Xbyak::CodeGenerator code{32_MB};
    const u8* start{};
    std::atomic<size_t> published_size{0};
};

WalkerCode& Walkers() {
    static WalkerCode bine_walkers;
    return bine_walkers;
}

/// Supply zero for this failed load only. Patching the shared MOV raced with other threads'
/// fault handlers and permanently discarded valid data on later draws using the same walker.
bool HandleFaultingWalkerLoad(void* bine_context, void* bine_faultAddress) {
    WalkerCode& bine_walkers = Walkers();
    const u8* const bine_code = static_cast<const u8*>(Common::GetRip(bine_context));
    const size_t bine_publishedSize = bine_walkers.published_size.load(std::memory_order_acquire);
    if (!bine_publishedSize || bine_code < bine_walkers.start ||
        bine_code >= bine_walkers.start + bine_publishedSize) {
        return false;
    }
    ZydisDecodedInstruction bine_instruction;
    ZydisDecodedOperand bine_operands[ZYDIS_MAX_OPERAND_COUNT];
    const ZyanStatus bine_status = Common::Decoder::Instance()->decodeInstruction(
        bine_instruction, bine_operands, const_cast<u8*>(bine_code), 15);
    if (!ZYAN_SUCCESS(bine_status) || bine_instruction.mnemonic != ZYDIS_MNEMONIC_MOV ||
        bine_operands[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
        bine_operands[1].type != ZYDIS_OPERAND_TYPE_MEMORY) {
        return false;
    }
    auto& bine_registers = static_cast<ucontext_t*>(bine_context)->uc_mcontext.gregs;
    switch (bine_operands[0].reg.value) {
    case ZYDIS_REGISTER_RDI:
        bine_registers[REG_RDI] = 0;
        break;
    case ZYDIS_REGISTER_R10D:
        bine_registers[REG_R10] = 0; // a 32-bit MOV also clears the upper half
        break;
    default:
        return false;
    }
    bine_registers[REG_RIP] += bine_instruction.length;
    static std::atomic<u64> bine_faults{0};
    const u64 bine_count = bine_faults.fetch_add(1, std::memory_order_relaxed) + 1;
    if (bine_count <= 5 || (bine_count & (bine_count - 1)) == 0) {
        LOG_WARNING(Render_Recompiler, "SRT walker read unavailable memory at {} (instruction {}, "
                    "{} reads so far); supplied zero for this draw", bine_faultAddress,
                    static_cast<const void*>(bine_code), bine_count);
    }
    return true;
}

/// The walker buffer, with the fault handler registered on first use (lock held).
Xbyak::CodeGenerator& WalkerBuffer(WalkerCode& bine_walkers) {
    if (!bine_walkers.start) {
        bine_walkers.start = bine_walkers.code.getCurr();
        // After the memory tracking handler.
        constexpr u32 bine_priority = 2;
        Core::Signals::Instance()->RegisterAccessViolationHandler(HandleFaultingWalkerLoad,
                                                                  bine_priority);
    }
    return bine_walkers.code;
}

} // namespace

struct SrtWalkerArena::Impl {
    std::unique_lock<std::mutex> lock;
    Xbyak::CodeGenerator* code{};
};

SrtWalkerArena::SrtWalkerArena() : impl{std::make_unique<Impl>()} {
    WalkerCode& bine_walkers = Walkers();
    impl->lock = std::unique_lock<std::mutex>{bine_walkers.mutex};
    impl->code = &WalkerBuffer(bine_walkers);
}

SrtWalkerArena::~SrtWalkerArena() = default;

Xbyak::CodeGenerator& SrtWalkerArena::Code() {
    return *impl->code;
}

void SrtWalkerArena::Publish() {
    impl->code->ready();
    Walkers().published_size.store(impl->code->getSize(), std::memory_order_release);
}

PFN_SrtWalker RegisterWalkerCode(const u8* bine_ptr, size_t bine_size) {
    WalkerCode& bine_walkers = Walkers();
    std::scoped_lock bine_lock{bine_walkers.mutex};
    Xbyak::CodeGenerator& bine_c = WalkerBuffer(bine_walkers);
    const auto bine_func = bine_c.getCurr<PFN_SrtWalker>();
    bine_c.db(bine_ptr, bine_size);
    bine_c.ready();
    bine_walkers.published_size.store(bine_c.getSize(), std::memory_order_release);
    return bine_func;
}

} // namespace Shader

#else

namespace Shader {

struct SrtWalkerArena::Impl {};

SrtWalkerArena::SrtWalkerArena() = default;

SrtWalkerArena::~SrtWalkerArena() = default;

Xbyak::CodeGenerator& SrtWalkerArena::Code() {
    UNREACHABLE_MSG("SrtWalkerArena unimplemented for target architecture.");
}

void SrtWalkerArena::Publish() {
    UNREACHABLE_MSG("SrtWalkerArena unimplemented for target architecture.");
}

PFN_SrtWalker RegisterWalkerCode(const u8* ptr, size_t size) {
    UNREACHABLE_MSG("RegisterWalkerCode unimplemented for target architecture.");
}

} // namespace Shader

#endif
