// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Which body layout a COND_EXEC is read with (BB_CP_COND_EXEC_LEGACY): a policy the packet
// layouts in cp_packets.h ask for, kept out of that header (and out of the test-only decoder).
#include "cp_packets.h"

#include "platform/ps4_core_api.h"

namespace BbCp {

bool CondExecLegacy() {
    static const bool legacy = bb_env_on("BB_CP_COND_EXEC_LEGACY") != 0;
    return legacy;
}

u32 CondExecLayoutDwords(u32 body_words) {
    return CondExecLegacy() ? std::min(body_words, 3u) : body_words;
}

} // namespace BbCp
