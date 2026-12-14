#include "view_heap_layout.hlsli"
// 005fe88ec1bdc0c7, mesh: Pre-skinned ped mesh shader (fp16 OSG1, +envBuf rain, +aniso, +maskB, +fbBuf).
// Uses NATEZEE_NATIVE_F16_IO so build.rs compiles native fp16 OSG1 rows matching paired PS 93667197d3d05e1c.
// Shared implementation lives in ped_mesh_family2_common.hlsli.

#define PED2_VARIANT_005F
#include "ped_mesh_family2_common.hlsli"
