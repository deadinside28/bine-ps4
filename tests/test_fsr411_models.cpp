// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// FSR 4.1.2's INT8 Lite model is offered when its asset set (lite/<set>/initializer.bin) is
// there; AvailableModels must not hide it behind a device feature and must not count it twice.
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#include "fsr411.h"

static void Touch(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "wb");
    assert(f);
    std::fputs("x", f);
    std::fclose(f);
}

static void Folder(const std::string& path) {
    assert(mkdir(path.c_str(), 0700) == 0 || errno == EEXIST);
}

int main() {
    char dir[] = "/tmp/bbport-fsr411-models-XXXXXX";
    assert(mkdtemp(dir));
    const std::string root = dir;

    // Only Lite, as an integrated GPU (RDNA 3.5 APU, Steam Deck) builds it.
    Folder(root + "/lite");
    Folder(root + "/lite/t1080_m0");
    Touch(root + "/lite/t1080_m0/initializer.bin");
    Fsr411::Features features;
    assert(Fsr411::AvailableModels(root, features) == (1u << 4));

    // The other models' folders are independent of Lite's.
    Folder(root + "/navi2");
    Folder(root + "/navi2/t1080_m0");
    Touch(root + "/navi2/t1080_m0/initializer.bin");
    assert(Fsr411::AvailableModels(root, features) == ((1u << 4) | (1u << 3)));

    // fp8_matrices does not make an absent FP8 set available, and does not hide Lite.
    features.fp8_matrices = true;
    assert(Fsr411::AvailableModels(root, features) == ((1u << 4) | (1u << 3)));
    Folder(root + "/fp8");
    Folder(root + "/fp8/t1080_m0");
    Touch(root + "/fp8/t1080_m0/initializer.bin");
    assert(Fsr411::AvailableModels(root, features) == ((1u << 4) | (1u << 3) | (1u << 1)));

    // An initializer dropped from the Lite set takes the model away.
    std::remove((root + "/lite/t1080_m0/initializer.bin").c_str());
    assert(Fsr411::AvailableModels(root, features) == ((1u << 3) | (1u << 1)));

    // Faster FSR 4 by cyboman (lite_exact, lite_lossy) are offered independently.
    Folder(root + "/lite_exact");
    Folder(root + "/lite_exact/t1080_m0");
    Touch(root + "/lite_exact/t1080_m0/initializer.bin");
    assert(Fsr411::AvailableModels(root, features) == ((1u << 3) | (1u << 1) | (1u << 5)));
    Folder(root + "/lite_lossy");
    Folder(root + "/lite_lossy/t1080_m0");
    Touch(root + "/lite_lossy/t1080_m0/initializer.bin");
    assert(Fsr411::AvailableModels(root, features) == ((1u << 3) | (1u << 1) | (1u << 5) | (1u << 6)));

    std::string cleanup = "rm -rf '" + root + "'";
    assert(std::system(cleanup.c_str()) == 0);
    std::puts("FSR 4.1.1 models: Lite assets and AvailableModels PASS");
    return 0;
}
