// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine mod pass example (docs/MODDING.md): soft vignette + animated film grain + a gentle color
// grade. `source` is the finished frame (after the game's UI and the port's display encoding),
// `uv` is 0..1 over it, `pc.params` are the 16 numbers from mod.toml's [[pass]], and
// `pc.size_time.xy` is the frame size in pixels, `.z` the port's monotonic clock in seconds.
#version 450

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

layout(binding = 0) uniform sampler2D source;

layout(push_constant) uniform Pass {
    vec4 params[4];
    vec4 size_time;
} pc;

float Grain(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

void main() {
    vec3 rgb = texture(source, uv).rgb;
    const float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));

    // Saturation, contrast around 0.5, lift, then gamma.
    rgb = mix(vec3(luma), rgb, pc.params[1].x);
    rgb = (rgb - 0.5) * pc.params[1].y + 0.5 + pc.params[1].z;
    rgb = pow(max(rgb, vec3(0.0)), vec3(pc.params[1].w));
    rgb += pc.params[2].rgb;

    // Round vignette: 0 in the middle, 1 at the widest edge, aspect-corrected.
    const float aspect = pc.size_time.x / max(pc.size_time.y, 1.0);
    vec2 p = (uv - 0.5) * 2.0;
    p.x *= aspect;
    const float radius = length(p) / length(vec2(aspect, 1.0));
    const float vignette =
        smoothstep(pc.params[0].y, max(pc.params[0].z, pc.params[0].y + 0.001), radius);
    rgb *= 1.0 - pc.params[0].x * vignette;

    // Grain is strongest in the shadows, and steps at 24 Hz so it reads as film, not noise.
    const float tick = floor(pc.size_time.z * 24.0);
    const float grain = Grain(uv * pc.size_time.xy + tick) - 0.5;
    rgb += grain * pc.params[0].w * (1.0 - 0.6 * luma);

    color = vec4(clamp(rgb, 0.0, 1.0), 1.0);
}
