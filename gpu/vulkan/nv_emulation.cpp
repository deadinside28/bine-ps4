// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "vulkan/nv_emulation.h"

#include <cstdio>
#include <cstdlib>

#include "shim/bb_env.h"

namespace Vulkan::NvEmulation {

bool Enabled() {
    static const bool enabled = [] {
        if (!bb_env_on("BB_EMULATE_NV_LIMITS")) {
            return false;
        }
        // Read before ImitateNvidia() in Instance::ReadProperties, so its one-shot initialisation
        // sees the variable and takes NVIDIA's driver ID, alignments and memory path. The flag is
        // documented as BB_IMITATE_NVIDIA plus NVIDIA's limits, so an explicit contrary value is
        // overridden: otherwise the 32-lane mode would run without the NVIDIA driver ID.
        const char* const bine_imitate = bb_env("BB_IMITATE_NVIDIA");
        if (bine_imitate != nullptr && bine_imitate[0] == '0') {
            std::printf("GPU: BB_EMULATE_NV_LIMITS=1 overrides BB_IMITATE_NVIDIA=%s\n",
                        bine_imitate);
        }
        setenv("BB_IMITATE_NVIDIA", "1", 1);
        return true;
    }();
    return enabled;
}

bool ExtensionMissing(std::string_view name) {
    constexpr std::string_view Kept = "VK_AMD_device_coherent_memory";
    return name.starts_with("VK_AMD_") && name != Kept;
}

} // namespace Vulkan::NvEmulation
