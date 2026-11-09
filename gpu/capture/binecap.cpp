// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "capture/binecap.h"

#include <cctype>
namespace BineCap {

const char* StageName(Stage stage) noexcept {
    switch (stage) {
    case Stage::Vertex: return "vs";
    case Stage::Pixel: return "ps";
    case Stage::Compute: return "cs";
    case Stage::Geometry: return "gs";
    case Stage::Hull: return "hs";
    case Stage::Domain: return "ds";
    }
    return "?";
}

const char* DescriptorKindName(DescriptorKind kind) noexcept {
    switch (kind) {
    case DescriptorKind::Buffer: return "V#";
    case DescriptorKind::Image: return "T#";
    case DescriptorKind::Sampler: return "S#";
    }
    return "?";
}

bool ParseStage(std::string_view text, Stage& out) noexcept {
    std::string lower;
    lower.reserve(text.size());
    for (const char c : text) {
        lower.push_back(char(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lower == "vs" || lower == "vertex") {
        out = Stage::Vertex;
    } else if (lower == "ps" || lower == "pixel" || lower == "fragment") {
        out = Stage::Pixel;
    } else if (lower == "cs" || lower == "compute") {
        out = Stage::Compute;
    } else if (lower == "gs" || lower == "geometry") {
        out = Stage::Geometry;
    } else if (lower == "hs" || lower == "hull") {
        out = Stage::Hull;
    } else if (lower == "ds" || lower == "domain") {
        out = Stage::Domain;
    } else {
        return false;
    }
    return true;
}
} // namespace BineCap
