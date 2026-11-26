// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shader/v2/decode/gcn_register_model.h"
#include "shader/v2/ir/emitter.h"

namespace GcnV2::Ir {

u32 Emitter::Scc() {
    return ValueOfVar(GcnReg::Scc());
}

void Emitter::SetScc(u32 value) {
    DefineVar(GcnReg::Scc(), EnsureType(value, Type::U1));
}

u32 Emitter::Exec() {
    return ValueOfVar(GcnReg::Exec());
}

void Emitter::SetExec(u32 value) {
    DefineVar(GcnReg::Exec(), EnsureType(value, Type::B64));
}

} // namespace GcnV2::Ir
