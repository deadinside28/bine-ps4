// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: pixel and structural image comparison for the headless validation gate. No external
// image library: PPM (P6) and PAM (P7) are the formats, and the metrics are plain C++20.
//
// `ssim` is the mean structural similarity over non-overlapping 8x8 windows on Rec.709 luma
// (partial edge windows keep their real size). `delta_e` is a FLIP-like perceptual error: the
// mean CIELAB dE76 between the two images divided by 100 (so black vs white is 1.0), clamped to
// [0, 1]. Identical images give ssim == 1.0, delta_e == 0 and infinite PSNR exactly.
#pragma once

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "common/types.h"

namespace ImageDiff {

inline constexpr u32 MaxDimension = 16384;
/// RGBA bytes accepted from a file. The capture references are much smaller; this only guards
/// the CLI against a hostile PPM/PAM header.
inline constexpr u64 MaxImageBytes = 256ull << 20;

struct Image {
    u32 width = 0;
    u32 height = 0;
    std::vector<u8> rgba; ///< row-major RGBA8

    [[nodiscard]] bool Valid() const noexcept {
        if (width == 0 || height == 0 || width > MaxDimension || height > MaxDimension) {
            return false;
        }
        return u64(width) * height * 4 == rgba.size();
    }

    [[nodiscard]] bool operator==(const Image&) const = default;
};

struct Metrics {
    u32 max_abs_diff = 0;         ///< largest per-channel absolute difference (0..255)
    u64 differing_pixels = 0;     ///< pixels where any channel differs
    double differing_fraction = 0.0;
    double mean_abs_error = 0.0;  ///< mean per-channel absolute difference (0..255)
    double psnr = 0.0;            ///< infinity for identical images
    double ssim = 0.0;            ///< 1.0 for identical images
    double delta_e = 0.0;         ///< 0.0 for identical images, 0..1
};

/// Both images must be valid and have the same dimensions.
[[nodiscard]] bool Compare(const Image& candidate, const Image& reference, Metrics& out,
                           std::string* error = nullptr);

/// Visual difference map: per-channel |candidate - reference| scaled by 8, alpha 255. Identical
/// images are black. Dimensions must match.
[[nodiscard]] Image DiffMap(const Image& candidate, const Image& reference);

/// PPM (P6, maxval 255) and PAM (P7, RGB or RGB_ALPHA, maxval 255). `Load` sniffs the magic.
[[nodiscard]] bool LoadPpm(const std::string& path, Image& out, std::string* error = nullptr);
[[nodiscard]] bool SavePpm(const std::string& path, const Image& image,
                           std::string* error = nullptr);
[[nodiscard]] bool LoadPam(const std::string& path, Image& out, std::string* error = nullptr);
[[nodiscard]] bool SavePam(const std::string& path, const Image& image,
                           std::string* error = nullptr);
[[nodiscard]] bool Load(const std::string& path, Image& out, std::string* error = nullptr);

} // namespace ImageDiff
