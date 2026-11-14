// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <array>
#include <string>
#include "common/types.h"

namespace GcnV2::Ir { struct Program; }

namespace Vulkan::V2Ready {
u64 StageState(u64 state, u32 page_shift);
/// The initial live subset requires bounded, direct UD roots. Nested/dynamic SRTs retain
/// the old path until admission can prove every table's independence from CE.
bool RootSpans(const GcnV2::Ir::Program& program, u16& mask,
               std::array<u32, 16>& bytes, std::string& reason);
}
