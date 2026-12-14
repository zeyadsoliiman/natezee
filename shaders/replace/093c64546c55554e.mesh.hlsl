#include "view_heap_layout.hlsli"
// 093c64546c55554e, mesh: Layered pre-skinned ped mesh shader (full f32 OSG1, +envBuf rain, worldB+aniso in MS).
// Paired with PS 818a9a0ec6a53abb, 1b76b94a7050f184, 55cf1a9737f7672f.
// Shared implementation lives in ped_mesh_family2_common.hlsli.

#define PED2_VARIANT_LAYERED_F32
#include "ped_mesh_family2_common.hlsli"
