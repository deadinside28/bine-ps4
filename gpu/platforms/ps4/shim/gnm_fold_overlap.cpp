// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "shim/gnm_fold_overlap.h"

#include "shim/gnm_record_table.h"
#include "shim/gnm_state.h"

namespace BbGnmShadow {

bool BeginSubmissionOverlap(std::uint64_t stamp) {
    // The record table's reuse bound does not depend on the fold being done: the decoder moves
    // on, and records of lower stamps can never be asked for again.
    if (stamp != 0) {
        RecordTable::RetireBefore(stamp);
    }
    return FoldPending(stamp);
}

} // namespace BbGnmShadow
