// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "bine/frontend.h"

namespace BineHost {

void PopulateCoreApiTables(BineCoreApi& api);
void RefreshGameVkEnvFlags() noexcept;
const BineGpuHostApi* GetMonolithicGpuHostApi();

} // namespace BineHost
