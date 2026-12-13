// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cassert>
#include <cstdio>
#include <cstdlib>

#include <bine/gpu_render_abi.h>

#include "render/pipeline_gpl.h"
#include "shim/bb_env.h"
#include "shim/bbport_toggles.h"

namespace {
void SetEnv(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1); else unsetenv(name);
#endif
    bb_env_invalidate_cache();
}
} // namespace

int main() {
    using namespace Vulkan;
    SetEnv("BB_GPL_EDS3", nullptr);
    GplManager::SetEds3DeviceSupportedForTest(true);
    assert(Toggles::GplEds3Enabled() && GplManager::IsEds3PreRasterActive());

    SetEnv("BB_GPL_EDS3", "0");
    assert(!Toggles::GplEds3Enabled() && !GplManager::IsEds3PreRasterActive());

    SetEnv("BB_GPL_EDS3", "1");
    GplManager::SetEds3DeviceSupportedForTest(false);
    assert(Toggles::GplEds3Enabled() && !GplManager::IsEds3PreRasterActive());
    GplManager::SetEds3DeviceSupportedForTest(true);
    SetEnv("BB_GPL_EDS3", nullptr);

    const vk::PipelineLayout layout{reinterpret_cast<VkPipelineLayout>(uintptr_t{0x12340000u})};
    GplPreRasterKey k_a{.vs_hash = 0xCAFEBABE11223344ULL, .gs_hash = 0x55ULL, .layout = layout,
                        .patch_control_points = 3u};
    GplPreRasterKey k_b = k_a;
    k_b.polygon_mode = vk::PolygonMode::eLine;
    k_b.provoking_vertex = vk::ProvokingVertexModeEXT::eLastVertex;
    k_b.negative_one_to_one = true;
    k_b.depth_clip_enable = false;
    k_b.depth_clamp_enable = true;

    assert(!(k_a == k_b) && GplPreRasterKeyHash{}(k_a) != GplPreRasterKeyHash{}(k_b));
    NormalizePreRasterKeyEds3(k_b);
    assert(k_a == k_b && GplPreRasterKeyHash{}(k_a) == GplPreRasterKeyHash{}(k_b));
    std::printf("bine-ps4 test_pipeline_gpl: PASS\n");
    return 0;
}
