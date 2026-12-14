#include "view_heap_layout.hlsli"
// 4ee6e34d8e008c63, mesh: Layered pre-skinned ped mesh shader (fp16 OSG1, no envBuf rain).
// Uses NATEZEE_NATIVE_F16_IO so build.rs compiles native fp16 OSG1 rows matching paired PS a0f0a3c97bd2074d.
// Shared implementation lives in ped_mesh_family2_common.hlsli.

#define PED2_VARIANT_4EE6
#include "ped_mesh_family2_common.hlsli"
