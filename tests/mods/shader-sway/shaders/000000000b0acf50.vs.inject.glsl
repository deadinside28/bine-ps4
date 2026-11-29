// bine mod shader injection example (docs/MODDING.md): a sine sway of this vertex program's
// final clip-space position. `clip` is gl_Position after the port's epilogue; `time` is seconds
// since the port started; params[0] is the vec4 from mod.toml's [shader_inject].
vec4 p = clip;
float phase = time * params[0].w + p.x * params[0].z;
p.x += sin(phase) * params[0].x * p.w;
p.y += cos(phase * 0.7) * params[0].y * p.w;
clip = p;
