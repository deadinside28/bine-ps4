// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the last pass before the swapchain. SDR: linear color encoded with the sRGB curve,
// its exponent shifted by the user's gamma (1: the standard curve); sRGB-encoded sources read
// through a UNORM view are decoded first. HDR: passed through. sharpen > 0 (no upscaler): RCAS
// (FSR 1's robust contrast-adaptive sharpening) over the source's texel and its 4 neighbours.
#version 450

layout(binding = 0) uniform sampler2D source;
layout(location = 0) out vec4 color;
layout(location = 0) in vec2 uv;

layout(push_constant) uniform Settings {
    float gamma;
    bool hdr;
    bool srgb_input;
    float sharpen;
} settings;

vec3 Encode(vec3 lin) {
    const float slope = 12.92 / settings.gamma;
    const vec3 lo = lin * slope;
    const vec3 hi = pow(lin, vec3(1.0 / (3.4 - settings.gamma))) * 1.055 - vec3(0.055);
    return mix(lo, hi, step(vec3(0.0031308), lin));
}

vec3 Decode(vec3 enc) {
    const vec3 lo = enc * (1.0 / 12.92);
    const vec3 scaled = max(enc + vec3(0.055), vec3(0.0)) / 1.055;
    const vec3 hi = pow(scaled, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), enc));
}

vec3 Linear(vec3 rgb) {
    return settings.srgb_input ? Decode(rgb) : rgb;
}

// RCAS: the most negative lobe that keeps the result within the neighbours' range (no ringing),
// at most 3/16, scaled by the strength (1: AMD's strongest).
vec3 Rcas(vec3 e) {
    const vec2 inv_dim = 1.0 / vec2(textureSize(source, 0));
    const vec3 n = clamp(Linear(texture(source, uv + vec2(0.0, -inv_dim.y)).rgb), 0.0, 1.0);
    const vec3 w = clamp(Linear(texture(source, uv + vec2(-inv_dim.x, 0.0)).rgb), 0.0, 1.0);
    const vec3 ea = clamp(Linear(texture(source, uv + vec2(inv_dim.x, 0.0)).rgb), 0.0, 1.0);
    const vec3 s = clamp(Linear(texture(source, uv + vec2(0.0, inv_dim.y)).rgb), 0.0, 1.0);
    const vec3 lo = min(n, min(w, min(ea, s)));
    const vec3 hi = max(n, max(w, max(ea, s)));
    const vec3 bound_lo = -lo / max(4.0 * hi, 1e-4);
    const vec3 bound_hi = (1.0 - hi) / min(4.0 * lo - 4.0, -1e-4);
    const vec3 weight_rgb = max(bound_lo, bound_hi);
    const float peak = max(weight_rgb.r, max(weight_rgb.g, weight_rgb.b));
    const float weight = clamp(peak, -0.1875, 0.0) * min(settings.sharpen, 1.0);
    return (e + weight * (n + w + ea + s)) / (1.0 + 4.0 * weight);
}

void main() {
    vec4 texel = texture(source, uv);
    if (settings.hdr) {
        color = texel;
        return;
    }
    texel.rgb = Linear(texel.rgb);
    if (settings.sharpen > 0.0) {
        texel.rgb = Rcas(clamp(texel.rgb, 0.0, 1.0));
    }
    color = vec4(Encode(texel.rgb), texel.a);
}
