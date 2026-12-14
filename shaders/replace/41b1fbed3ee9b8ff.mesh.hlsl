#include "view_heap_layout.hlsli"
// 41b1fbed3ee9b8ff, mesh: Layered pre-skinned ped mesh shader (fp16 OSG1, +envBuf rain).
// Uses NATEZEE_NATIVE_F16_IO so build.rs compiles native fp16 OSG1 rows matching paired PS b36c288fccc767b0 & c51614f3ef3daea4.
// Shared implementation lives in ped_mesh_family2_common.hlsli.

#define PED2_VARIANT_41B1
#include "ped_mesh_family2_common.hlsli"
