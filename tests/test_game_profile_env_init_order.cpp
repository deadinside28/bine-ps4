// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// Regression test for Task 140b (Static Initialization Order Fiasco):
// Verifies that querying GameVkDirect / ShaderV2 / GPL / bridge flags before Game::Select(serial)
// (including from libbbgpu's static constructor at dlopen) does not permanently freeze
// BB_GAME_VK_DIRECT / BB_V2_READY / BB_GAME_VK_DIRECT_HOOK_DIRECT / bridge flags to 0, and that
// an explicit user rollback (BB_GAME_VK_DIRECT=0) is never overwritten by the game profile.

#include "games/game_profile.h"
#include "platform/ps4_core_api.h"
#include "render/game_vk_hook_direct.h"
#include "render/game_vk_recorder.h"
#include "render/pipeline_gpl.h"
#include "render/shader_v2.h"
#include "shim/bb_env.h"
#include "shim/bine_core_api_populate.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (false)

namespace {

void UnsetProfileEnvVars() {
    ::unsetenv("BB_GAME_PROFILE");
    ::unsetenv("BB_GAME_VK_DIRECT");
    ::unsetenv("BB_GAME_VK_DIRECT_HOOK_DIRECT");
    ::unsetenv("BB_V2_READY");
    ::unsetenv("BB_V2_READY_ADMIT_RECORD");
    ::unsetenv("BB_V2_READY_SCAN_OFF_CAPTURED");
    ::unsetenv("BB_ZERO_CP_ASSEMBLER");
    ::unsetenv("BB_ZERO_CP");
    ::unsetenv("BB_SHADER_PRECOMPILE_GPL");
    ::unsetenv("BB_PASS_DB_CTL_FILTER");
    ::unsetenv("BB_IMAGE_DCC_RT");
    bb_env_invalidate_cache();
}

} // namespace

int main() {
    // 1. Simulate launch without BB_GAME_VK_DIRECT / BB_V2_READY in the process environment.
    //    libbbgpu's static constructor already ran RegisterMonolithicBridge() ->
    //    PopulateCoreApiTables() before main(); also explicitly query all getters + refresh
    //    bridge flags beforehand to guarantee every cache slot is populated with the pre-profile
    //    (Off) state.
    UnsetProfileEnvVars();
    BineHost::RefreshGameVkEnvFlags();

    const BineGameVkDirectOps* gvk = BinePs4::GameVk();
    CHECK(gvk != nullptr);
    CHECK(gvk->enabled != nullptr);
    CHECK(gvk->enabled_ptr != nullptr);
    CHECK(gvk->hook_direct_enabled != nullptr);
    CHECK(gvk->hook_direct_enabled_ptr != nullptr);
    CHECK(gvk->on_demand_admit_enabled != nullptr);

    CHECK(!Vulkan::GameVkDirect::Enabled());
    CHECK(!Vulkan::GameVkDirect::HookDirectEnabled());
    CHECK(!Vulkan::GameVkDirect::OnDemandAdmitEnabled());
    CHECK(!Vulkan::GameVkDirect::DbCtlFilterEnabled());
    CHECK(!Vulkan::ShaderV2::ReadyWanted());
    CHECK(!Vulkan::GplManager::IsEnabledByEnv());
    CHECK(gvk->enabled() == 0);
    CHECK(*gvk->enabled_ptr == 0);
    CHECK(gvk->hook_direct_enabled() == 0);
    CHECK(*gvk->hook_direct_enabled_ptr == 0);
    CHECK(gvk->on_demand_admit_enabled() == 0);

    // 2. Select Bloodborne (CUSA03173): profile defaults must enable D1 + HookDirect + Ready + GPL
    //    and update the bridge's cached flag pointers.
    Game::Select("CUSA03173");

    CHECK(Vulkan::GameVkDirect::Enabled());
    CHECK(Vulkan::GameVkDirect::HookDirectEnabled());
    CHECK(Vulkan::GameVkDirect::OnDemandAdmitEnabled());
    CHECK(Vulkan::GameVkDirect::DbCtlFilterEnabled());
    CHECK(Vulkan::ShaderV2::ReadyWanted());
    CHECK(Vulkan::GplManager::IsEnabledByEnv());
    CHECK(gvk->enabled() != 0);
    CHECK(*gvk->enabled_ptr != 0);
    CHECK(gvk->hook_direct_enabled() != 0);
    CHECK(*gvk->hook_direct_enabled_ptr != 0);
    CHECK(gvk->on_demand_admit_enabled() != 0);

    // 3. Explicit user rollback (BB_GAME_VK_DIRECT=0) must NOT be overwritten by Game::Select.
    UnsetProfileEnvVars();
    ::setenv("BB_GAME_VK_DIRECT", "0", 1);
    bb_env_invalidate_cache();
    Game::Select("CUSA03173");

    CHECK(!Vulkan::GameVkDirect::Enabled());
    CHECK(!Vulkan::GameVkDirect::HookDirectEnabled());
    CHECK(!Vulkan::GameVkDirect::OnDemandAdmitEnabled());
    CHECK(!Vulkan::GplManager::IsEnabledByEnv());
    CHECK(gvk->enabled() == 0);
    CHECK(*gvk->enabled_ptr == 0);
    CHECK(gvk->hook_direct_enabled() == 0);
    CHECK(*gvk->hook_direct_enabled_ptr == 0);
    CHECK(gvk->on_demand_admit_enabled() == 0);
    // BB_V2_READY=full is still applied from the profile even when D1 is rolled back.
    CHECK(Vulkan::ShaderV2::ReadyWanted());

    // 4. Verify inFAMOUS Second Son (CUSA00004) defaults (including BB_IMAGE_DCC_RT=1).
    UnsetProfileEnvVars();
    BineHost::RefreshGameVkEnvFlags();
    CHECK(!Vulkan::GameVkDirect::Enabled());
    CHECK(*gvk->enabled_ptr == 0);
    Game::Select("CUSA00004");
    CHECK(Vulkan::GameVkDirect::Enabled());
    CHECK(Vulkan::GameVkDirect::HookDirectEnabled());
    CHECK(Vulkan::GameVkDirect::OnDemandAdmitEnabled());
    CHECK(*gvk->enabled_ptr != 0);
    CHECK(*gvk->hook_direct_enabled_ptr != 0);
    CHECK(bb_env_on("BB_IMAGE_DCC_RT") != 0);

    std::printf("PASS: test_game_profile_env_init_order\n");
    return 0;
}
