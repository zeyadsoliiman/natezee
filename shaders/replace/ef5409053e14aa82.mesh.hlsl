#include "view_heap_layout.hlsli"
// ef5409053e14aa82, mesh: Layered pre-skinned ped mesh shader (full f32 OSG1, identical semantics to 093c64546c55554e).
// Paired with PS 94d281151ca58b4f, a43f3997acc45363, 06d8cea6aafd5613.
// Shared implementation lives in ped_mesh_family2_common.hlsli.

#define PED2_VARIANT_LAYERED_F32
#include "ped_mesh_family2_common.hlsli"
