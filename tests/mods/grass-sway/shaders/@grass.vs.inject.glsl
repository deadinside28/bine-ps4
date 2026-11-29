// bine mod shader injection example (docs/MODDING.md): the file name says render.grass_vs, and
// profiles/bloodborne.toml supplies that program's hash, so the mod carries no game-specific
// hash. `clip` is the program's final clip-space position, `time` seconds since the port
// started, and params[0] the vec4 from mod.toml's [shader_inject].
vec4 p = clip;
float phase = time * params[0].w + p.x * params[0].z;
p.x += sin(phase) * params[0].x * p.w;
p.y += cos(phase * 0.7) * params[0].y * p.w;
clip = p;
