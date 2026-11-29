// bine Step 2 example (docs/mods/injections.md): wind sway plus grass trampled around a moving
// point. `vertex_pos` is model space, `time` seconds, and the four vec4s carry the trample:
//   mod_params[0] = (x, y, z, radius)  the live centre (the Lua script keeps it in front of the
//                                      camera); the radius is in the game's model/world units,
//   mod_params[1..3] = (x, y, z, weight)  the recent steps, the weight fading from 1 to 0.
// The root of a blade (vertex_pos.y == 0) never moves, so blades stay rooted.

float height = clamp(vertex_pos.y, 0.0, 1.0);

// Wind: the tip sways slowly around its own clip position while the root stays planted.
float phase = time * 3.0 + vertex_pos.x * 2.0 + vertex_pos.z * 1.7;
vec4 p = clip;
p.x += sin(phase) * 0.020 * p.w * height;
p.z += cos(phase * 0.7) * 0.016 * p.w * height;

// Trample: a smoothstep falloff in the XZ plane around the four points. The pushes add, so the
// ground between two footprints stays partly pressed instead of snapping back.
float radius = max(mod_params[0].w, 0.05);
float inner = radius * 0.35;
float span = max(radius - inner, 0.001);

vec2 d0 = vertex_pos.xz - mod_params[0].xz;
float t0 = clamp((radius - length(d0)) / span, 0.0, 1.0);
float s0 = t0 * t0 * (3.0 - 2.0 * t0);

vec2 d1 = vertex_pos.xz - mod_params[1].xz;
float t1 = clamp((radius - length(d1)) / span, 0.0, 1.0);
float s1 = t1 * t1 * (3.0 - 2.0 * t1) * mod_params[1].w;

vec2 d2 = vertex_pos.xz - mod_params[2].xz;
float t2 = clamp((radius - length(d2)) / span, 0.0, 1.0);
float s2 = t2 * t2 * (3.0 - 2.0 * t2) * mod_params[2].w;

vec2 d3 = vertex_pos.xz - mod_params[3].xz;
float t3 = clamp((radius - length(d3)) / span, 0.0, 1.0);
float s3 = t3 * t3 * (3.0 - 2.0 * t3) * mod_params[3].w;

vec2 push = d0 / max(length(d0), 0.001) * s0
          + d1 / max(length(d1), 0.001) * s1
          + d2 / max(length(d2), 0.001) * s2
          + d3 / max(length(d3), 0.001) * s3;
float bend = clamp(length(push), 0.0, 1.0);
vec2 side = push / max(length(push), 0.001);

// Away from the point and a little down; the height weight keeps the roots in place.
p.xyz += vec3(side.x * 0.55, -0.85, side.y * 0.55) * bend * height * p.w * 0.08;

clip = p;
