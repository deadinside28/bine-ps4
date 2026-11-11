// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "capture/image_diff.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <span>

namespace ImageDiff {

namespace {

constexpr double SsimC1 = (0.01 * 255.0) * (0.01 * 255.0);
constexpr double SsimC2 = (0.03 * 255.0) * (0.03 * 255.0);

bool Fail(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = std::move(message);
    }
    return false;
}

bool IsSpace(u8 c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

bool ReadFile(const std::string& path, std::vector<u8>& out, std::string* error) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        return Fail(error, "cannot open " + path);
    }
    const std::streamoff size = stream.tellg();
    if (size <= 0 || u64(size) > MaxImageBytes) {
        return Fail(error, "image file size is out of range");
    }
    out.resize(size_t(size));
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size()));
    if (!stream) {
        return Fail(error, "failed to read " + path);
    }
    return true;
}

/// Whitespace/comment-aware tokenizer for the PPM header. Tokens end at whitespace or '#'.
class Scanner {
public:
    explicit Scanner(std::span<const u8> data) : data_(data) {}

    [[nodiscard]] size_t at() const noexcept { return at_; }
    void seek(size_t at) noexcept { at_ = std::min(at, data_.size()); }

    bool Token(std::string_view& token) {
        SkipSpace();
        if (at_ >= data_.size()) {
            return false;
        }
        const size_t start = at_;
        while (at_ < data_.size() && !IsSpace(data_[at_]) && data_[at_] != '#') {
            ++at_;
        }
        token = std::string_view(reinterpret_cast<const char*>(data_.data() + start), at_ - start);
        return true;
    }

    bool Number(u32& value) {
        std::string_view token;
        if (!Token(token) || token.empty()) {
            return false;
        }
        u64 parsed = 0;
        for (const char c : token) {
            if (c < '0' || c > '9') {
                return false;
            }
            parsed = parsed * 10 + u64(c - '0');
            if (parsed > 0xFFFFFFFFull) {
                return false;
            }
        }
        value = u32(parsed);
        return true;
    }

private:
    void SkipSpace() {
        while (at_ < data_.size()) {
            if (IsSpace(data_[at_])) {
                ++at_;
            } else if (data_[at_] == '#') {
                while (at_ < data_.size() && data_[at_] != '\n') {
                    ++at_;
                }
            } else {
                break;
            }
        }
    }

    std::span<const u8> data_;
    size_t at_ = 0;
};

bool CheckDimensions(u32 width, u32 height, std::string* error) {
    if (width == 0 || height == 0 || width > MaxDimension || height > MaxDimension) {
        return Fail(error, "image dimensions are out of range");
    }
    if (u64(width) * height * 4 > MaxImageBytes) {
        return Fail(error, "image is larger than 256 MiB");
    }
    return true;
}

void ConvertRgbToRgba(std::span<const u8> source, u32 width, u32 height, Image& out) {
    out.width = width;
    out.height = height;
    out.rgba.resize(size_t(width) * height * 4);
    const size_t pixels = size_t(width) * height;
    for (size_t i = 0; i < pixels; ++i) {
        out.rgba[i * 4 + 0] = source[i * 3 + 0];
        out.rgba[i * 4 + 1] = source[i * 3 + 1];
        out.rgba[i * 4 + 2] = source[i * 3 + 2];
        out.rgba[i * 4 + 3] = 255;
    }
}

void ConvertRgbxToRgba(std::span<const u8> source, u32 width, u32 height, u32 depth,
                       Image& out) {
    out.width = width;
    out.height = height;
    out.rgba.resize(size_t(width) * height * 4);
    const size_t pixels = size_t(width) * height;
    for (size_t i = 0; i < pixels; ++i) {
        out.rgba[i * 4 + 0] = source[i * depth + 0];
        out.rgba[i * 4 + 1] = source[i * depth + 1];
        out.rgba[i * 4 + 2] = source[i * depth + 2];
        out.rgba[i * 4 + 3] = depth == 4 ? source[i * depth + 3] : 255;
    }
}

bool WriteAll(const std::string& path, const std::string& header,
              const std::vector<u8>& pixels, std::string* error) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        return Fail(error, "cannot open " + path + " for writing");
    }
    stream.write(header.data(), std::streamsize(header.size()));
    stream.write(reinterpret_cast<const char*>(pixels.data()), std::streamsize(pixels.size()));
    if (!stream) {
        return Fail(error, "failed to write " + path);
    }
    return true;
}

double Luma(const u8* rgba) {
    return 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2];
}

double Linearize(u8 value, const std::array<double, 256>& table) {
    return table[value];
}

struct Lab {
    double l = 0.0;
    double a = 0.0;
    double b = 0.0;
};

double LabF(double t) {
    constexpr double epsilon = 216.0 / 24389.0;
    constexpr double kappa = 841.0 / 108.0;
    constexpr double offset = 4.0 / 29.0;
    return t > epsilon ? std::cbrt(t) : kappa * t + offset;
}

Lab RgbaToLab(const u8* rgba, const std::array<double, 256>& linear) {
    const double r = Linearize(rgba[0], linear);
    const double g = Linearize(rgba[1], linear);
    const double b = Linearize(rgba[2], linear);
    // sRGB D65 -> XYZ, normalised by the D65 white point.
    const double x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    const double y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    const double z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
    const double fx = LabF(x);
    const double fy = LabF(y);
    const double fz = LabF(z);
    return Lab{116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)};
}

} // namespace

bool Compare(const Image& candidate, const Image& reference, Metrics& out, std::string* error) {
    out = Metrics{};
    if (!candidate.Valid() || !reference.Valid()) {
        return Fail(error, "image buffer does not match its dimensions");
    }
    if (candidate.width != reference.width || candidate.height != reference.height) {
        return Fail(error, "image dimensions differ");
    }
    const size_t pixels = size_t(candidate.width) * candidate.height;
    const u8* a = candidate.rgba.data();
    const u8* b = reference.rgba.data();

    u64 differing = 0;
    u64 sum_abs = 0;
    u64 sum_squared = 0;
    u32 max_abs = 0;
    for (size_t pixel = 0; pixel < pixels; ++pixel) {
        bool differs = false;
        for (size_t channel = 0; channel < 4; ++channel) {
            const u32 left = a[pixel * 4 + channel];
            const u32 right = b[pixel * 4 + channel];
            const u32 diff = left > right ? left - right : right - left;
            max_abs = std::max(max_abs, diff);
            sum_abs += diff;
            sum_squared += u64(diff) * diff;
            differs |= diff != 0;
        }
        differing += differs ? 1 : 0;
    }
    out.max_abs_diff = max_abs;
    out.differing_pixels = differing;
    out.differing_fraction = double(differing) / double(pixels);
    out.mean_abs_error = double(sum_abs) / double(pixels * 4);
    const double mse = double(sum_squared) / double(pixels * 4);
    out.psnr = mse == 0.0 ? std::numeric_limits<double>::infinity()
                          : 10.0 * std::log10((255.0 * 255.0) / mse);

    // SSIM on Rec.709 luma over non-overlapping 8x8 windows; edge windows shrink.
    double ssim_sum = 0.0;
    size_t windows = 0;
    for (u32 wy = 0; wy < candidate.height; wy += 8) {
        const u32 height = std::min(8u, candidate.height - wy);
        for (u32 wx = 0; wx < candidate.width; wx += 8) {
            const u32 width = std::min(8u, candidate.width - wx);
            double sum_a = 0.0, sum_b = 0.0;
            double sum_aa = 0.0, sum_bb = 0.0, sum_ab = 0.0;
            for (u32 y = 0; y < height; ++y) {
                const size_t row = size_t(wy + y) * candidate.width + wx;
                for (u32 x = 0; x < width; ++x) {
                    const double left = Luma(a + (row + x) * 4);
                    const double right = Luma(b + (row + x) * 4);
                    sum_a += left;
                    sum_b += right;
                    sum_aa += left * left;
                    sum_bb += right * right;
                    sum_ab += left * right;
                }
            }
            const double count = double(width) * height;
            const double mean_a = sum_a / count;
            const double mean_b = sum_b / count;
            const double var_a = sum_aa / count - mean_a * mean_a;
            const double var_b = sum_bb / count - mean_b * mean_b;
            const double cov = sum_ab / count - mean_a * mean_b;
            const double numerator =
                (2.0 * mean_a * mean_b + SsimC1) * (2.0 * cov + SsimC2);
            const double denominator =
                (mean_a * mean_a + mean_b * mean_b + SsimC1) * (var_a + var_b + SsimC2);
            ssim_sum += numerator / denominator;
            ++windows;
        }
    }
    out.ssim = windows == 0 ? 1.0 : ssim_sum / double(windows);

    // FLIP-like perceptual error: mean CIELAB dE76 / 100.
    std::array<double, 256> linear{};
    for (u32 value = 0; value < 256; ++value) {
        const double c = double(value) / 255.0;
        linear[value] = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    }
    double delta_sum = 0.0;
    for (size_t pixel = 0; pixel < pixels; ++pixel) {
        const Lab left = RgbaToLab(a + pixel * 4, linear);
        const Lab right = RgbaToLab(b + pixel * 4, linear);
        const double dl = left.l - right.l;
        const double da = left.a - right.a;
        const double db = left.b - right.b;
        const double delta = std::sqrt(dl * dl + da * da + db * db) / 100.0;
        delta_sum += std::min(1.0, delta);
    }
    out.delta_e = double(delta_sum) / double(pixels);
    return true;
}

Image DiffMap(const Image& candidate, const Image& reference) {
    Image out;
    if (!candidate.Valid() || !reference.Valid() ||
        candidate.width != reference.width || candidate.height != reference.height) {
        return out;
    }
    out.width = candidate.width;
    out.height = candidate.height;
    out.rgba.resize(candidate.rgba.size());
    for (size_t i = 0; i < candidate.rgba.size(); i += 4) {
        for (size_t channel = 0; channel < 3; ++channel) {
            const u32 left = candidate.rgba[i + channel];
            const u32 right = reference.rgba[i + channel];
            const u32 diff = (left > right ? left - right : right - left) * 8;
            out.rgba[i + channel] = u8(std::min(255u, diff));
        }
        out.rgba[i + 3] = 255;
    }
    return out;
}

bool LoadPpm(const std::string& path, Image& out, std::string* error) {
    std::vector<u8> data;
    if (!ReadFile(path, data, error)) {
        return false;
    }
    Scanner scanner(data);
    std::string_view magic;
    u32 width = 0, height = 0, maxval = 0;
    if (!scanner.Token(magic) || magic != "P6") {
        return Fail(error, "not a binary PPM (P6) file");
    }
    if (!scanner.Number(width) || !scanner.Number(height) || !scanner.Number(maxval)) {
        return Fail(error, "malformed PPM header");
    }
    if (maxval != 255) {
        return Fail(error, "only PPM maxval 255 is supported");
    }
    if (!CheckDimensions(width, height, error)) {
        return false;
    }
    // The header ends with exactly one whitespace byte; a second one only for CRLF. Consuming
    // arbitrary whitespace here would eat a pixel whose first byte is 0x20.
    size_t at = scanner.at();
    if (at >= data.size() || !IsSpace(data[at])) {
        return Fail(error, "PPM header has no terminator");
    }
    const u8 terminator = data[at++];
    if (terminator == '\r' && at < data.size() && data[at] == '\n') {
        ++at;
    }
    const u64 needed = u64(width) * height * 3;
    if (u64(data.size() - at) < needed) {
        return Fail(error, "PPM pixel data is truncated");
    }
    ConvertRgbToRgba(std::span<const u8>(data.data() + at, size_t(needed)), width, height, out);
    return true;
}

bool SavePpm(const std::string& path, const Image& image, std::string* error) {
    if (!image.Valid()) {
        return Fail(error, "image buffer does not match its dimensions");
    }
    std::vector<u8> pixels(size_t(image.width) * image.height * 3);
    for (size_t pixel = 0; pixel < size_t(image.width) * image.height; ++pixel) {
        pixels[pixel * 3 + 0] = image.rgba[pixel * 4 + 0];
        pixels[pixel * 3 + 1] = image.rgba[pixel * 4 + 1];
        pixels[pixel * 3 + 2] = image.rgba[pixel * 4 + 2];
    }
    const std::string header = "P6\n" + std::to_string(image.width) + " " +
                               std::to_string(image.height) + "\n255\n";
    return WriteAll(path, header, pixels, error);
}

bool LoadPam(const std::string& path, Image& out, std::string* error) {
    std::vector<u8> data;
    if (!ReadFile(path, data, error)) {
        return false;
    }
    if (data.size() < 2 || data[0] != 'P' || data[1] != '7') {
        return Fail(error, "not a PAM (P7) file");
    }
    u32 width = 0, height = 0, depth = 0, maxval = 0;
    bool have_width = false, have_height = false, have_depth = false, have_maxval = false;
    bool ended = false;
    size_t at = 2;
    while (at < data.size() && !ended) {
        const size_t line_start = at;
        while (at < data.size() && data[at] != '\n') {
            ++at;
        }
        size_t line_end = at;
        if (at < data.size()) {
            ++at;
        }
        while (line_end > line_start && IsSpace(data[line_end - 1])) {
            --line_end;
        }
        size_t begin = line_start;
        while (begin < line_end && IsSpace(data[begin])) {
            ++begin;
        }
        if (begin == line_end || data[begin] == '#') {
            continue;
        }
        size_t key_end = begin;
        while (key_end < line_end && !IsSpace(data[key_end])) {
            ++key_end;
        }
        const std::string_view key(reinterpret_cast<const char*>(data.data() + begin),
                                   key_end - begin);
        if (key == "ENDHDR") {
            ended = true;
            break;
        }
        size_t value_at = key_end;
        while (value_at < line_end && IsSpace(data[value_at])) {
            ++value_at;
        }
        const std::string_view value(reinterpret_cast<const char*>(data.data() + value_at),
                                     line_end - value_at);
        u64 parsed = 0;
        bool is_number = !value.empty();
        for (const char c : value) {
            if (c < '0' || c > '9') {
                is_number = false;
                break;
            }
            parsed = parsed * 10 + u64(c - '0');
            if (parsed > 0xFFFFFFFFull) {
                is_number = false;
                break;
            }
        }
        if (key == "WIDTH" && is_number) {
            width = u32(parsed);
            have_width = true;
        } else if (key == "HEIGHT" && is_number) {
            height = u32(parsed);
            have_height = true;
        } else if (key == "DEPTH" && is_number) {
            depth = u32(parsed);
            have_depth = true;
        } else if (key == "MAXVAL" && is_number) {
            maxval = u32(parsed);
            have_maxval = true;
        }
    }
    if (!ended || !have_width || !have_height || !have_depth || !have_maxval) {
        return Fail(error, "malformed PAM header");
    }
    if (maxval != 255) {
        return Fail(error, "only PAM maxval 255 is supported");
    }
    if (depth != 3 && depth != 4) {
        return Fail(error, "only PAM depth 3 (RGB) and 4 (RGB_ALPHA) are supported");
    }
    if (!CheckDimensions(width, height, error)) {
        return false;
    }
    const u64 needed = u64(width) * height * depth;
    if (u64(data.size() - at) < needed) {
        return Fail(error, "PAM pixel data is truncated");
    }
    ConvertRgbxToRgba(std::span<const u8>(data.data() + at, size_t(needed)), width, height, depth,
                      out);
    return true;
}

bool SavePam(const std::string& path, const Image& image, std::string* error) {
    if (!image.Valid()) {
        return Fail(error, "image buffer does not match its dimensions");
    }
    const std::string header = "P7\nWIDTH " + std::to_string(image.width) + "\nHEIGHT " +
                               std::to_string(image.height) +
                               "\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n";
    return WriteAll(path, header, image.rgba, error);
}

bool Load(const std::string& path, Image& out, std::string* error) {
    std::ifstream probe(path, std::ios::binary);
    if (!probe) {
        return Fail(error, "cannot open " + path);
    }
    char magic[2] = {};
    probe.read(magic, 2);
    if (!probe) {
        return Fail(error, "image file is too short");
    }
    if (magic[0] == 'P' && magic[1] == '6') {
        return LoadPpm(path, out, error);
    }
    if (magic[0] == 'P' && magic[1] == '7') {
        return LoadPam(path, out, error);
    }
    return Fail(error, "unknown image format (expected PPM P6 or PAM P7)");
}

} // namespace ImageDiff
