// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "shim/bb_env.h"
#ifndef BINE_DGPU_STANDALONE_TEST
#include "buffers/buffer_cache.h"
#include "render/scheduler.h"
#include "render/v2_ready.h"
#endif
#include "layer/bblayer_gpu_memory.h"

namespace {

bool DeviceClassSwitch(const char* name, bool integrated) noexcept {
#ifndef BINE_DGPU_STANDALONE_TEST
    return VideoCore::DeviceClassEnvOn(name, integrated);
#else
    const char* v = bb_env(name);
    if (v == nullptr || v[0] == '\0') {
        return !integrated;
    }
    return !bb_env_off(name);
#endif
}

bool MockTickFreeFalse(void*, std::uint64_t) noexcept {
    return false;
}

bool MockTickFreeTrue(void*, std::uint64_t) noexcept {
    return true;
}

void TestDeviceClassEnvDefaults() {
    unsetenv("BB_GAME_VK_DIRECT_READ_VB_MIRRORS");
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", false) == true);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", true) == false);

    setenv("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", "", 1);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", false) == true);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", true) == false);

    setenv("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", "0", 1);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", false) == false);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", true) == false);

    setenv("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", "1", 1);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", false) == true);
    assert(DeviceClassSwitch("BB_GAME_VK_DIRECT_READ_VB_MIRRORS", true) == true);
    unsetenv("BB_GAME_VK_DIRECT_READ_VB_MIRRORS");
}

void TestMirrorValidVersionAndSettledReadyTick() {
    BbLayer::GpuMemory mem{};
    mem.SetBlockShift(16);

    const std::uint64_t v0 = mem.ValidVersion();
    const VkBuffer fake_buf1 = reinterpret_cast<VkBuffer>(std::uintptr_t{0x1001});
    const VkBuffer fake_buf2 = reinterpret_cast<VkBuffer>(std::uintptr_t{0x2002});

    mem.AddMirror(0x200000ull, 0x40000ull, fake_buf1, 0x900000ull, nullptr, 42ull);
    const std::uint64_t v1 = mem.ValidVersion();
    assert(v1 > v0);

    auto m = mem.MirrorAt(0x200000ull);
    assert(m.has_value());
    assert(m->ready_tick == 42ull);

    mem.SetMirrorReadyTick(0x200000ull, 55ull);
    assert(mem.MirrorAt(0x200000ull)->ready_tick == 55ull);
    mem.SetMirrorReadyTick(0x200000ull, 12ull);
    assert(mem.MirrorAt(0x200000ull)->ready_tick == 55ull);

    assert(!mem.ClearSettledMirrorReadyTicks(&MockTickFreeFalse, nullptr));
    assert(mem.ValidVersion() == v1);
    assert(mem.MirrorAt(0x200000ull)->ready_tick == 55ull);

    assert(mem.ClearSettledMirrorReadyTicks(&MockTickFreeTrue, nullptr));
    const std::uint64_t v2 = mem.ValidVersion();
    assert(v2 > v1);
    assert(mem.MirrorAt(0x200000ull)->ready_tick == 0ull);

    mem.MarkValid(0x200000ull >> 16, 0x240000ull >> 16);
    const std::uint64_t v3 = mem.ValidVersion();
    mem.RemoveMirror(0x200000ull);
    const std::uint64_t v4 = mem.ValidVersion();
    assert(v4 > v3);
    mem.AddMirror(0x200000ull, 0x40000ull, fake_buf2, 0xA00000ull, nullptr, 77ull);
    const std::uint64_t v5 = mem.ValidVersion();
    assert(v5 > v4);
    mem.MarkInvalid(0x200000ull >> 16, 0x240000ull >> 16);
    mem.RemoveMirror(0x200000ull);
}

} // namespace

int main() {
    TestDeviceClassEnvDefaults();
    TestMirrorValidVersionAndSettledReadyTick();
#ifndef BINE_DGPU_STANDALONE_TEST
    (void)Vulkan::V2Ready::ShouldEmitPassHostBarrier(true);
    assert(!Vulkan::V2Ready::ShouldEmitPassHostBarrier(true));
    Vulkan::V2Ready::NoteHostWrite();
    assert(Vulkan::V2Ready::ShouldEmitPassHostBarrier(true));
    assert(!Vulkan::V2Ready::ShouldEmitPassHostBarrier(true));
    assert(Vulkan::V2Ready::DccBarrierFixEnabled());
    assert(Vulkan::Scheduler::KeepUnusedColorPassEnabled());
#endif
    std::printf("[PASS] dgpu-200fps-fixes-test: all coherence, ready_tick, and env checks passed\n");
    return 0;
}
