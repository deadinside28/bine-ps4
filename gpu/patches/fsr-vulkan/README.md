# Local changes to gpu/third_party/fsr-vulkan

`gpu/third_party/fsr-vulkan` is a tracked directory (upstream FireBurn/FSR-Vulkan `c64f093` with
these patches already applied); the patches are kept here as the record of the local changes
(`build.sh` applies them only to a tree that does not have them yet):

- `0001-...`: `BB_FSR4_PROFILE` (GPU time per FSR 4 pass) and `BB_FSR4_STATS` (driver
  statistics of each pass) in the FSR 4 v07 provider.
- `0002-...`: the FFX Vulkan backend never picks a protected memory type unless it asked for one.
  On RADV PHOENIX (Ryzen Z1 Extreme: ROG Ally, Legion Go) it picked one for FSR 3.1's
  device-local resources, and the scene was white or full of colored noise (#85). Also sent to
  FireBurn/FSR-Vulkan#1.
- `0003-...`: `FFX_VK_PORTABLE_CONTEXT_NO_OPTICAL_FLOW` for the FSR 3.1 portable frame-generation
  context (`BB_FG_OPTICAL_FLOW=0`): `ffxOpticalflowContextDispatch` is skipped and the optical-flow
  vector and scene-change images are cleared once (zero flow, no scene change).
