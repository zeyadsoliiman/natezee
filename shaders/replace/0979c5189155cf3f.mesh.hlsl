#include "view_heap_layout.hlsli"
// 0979c5189155cf3f, mesh: Compact pre-skinned ped mesh shader (fp16 OSG1, no envBuf, no aniso, +fbBuf).
// Uses NATEZEE_NATIVE_F16_IO so build.rs compiles native fp16 OSG1 rows matching paired PS 9716fb5c196992bd.
// Shared implementation lives in ped_mesh_family2_common.hlsli.

#define PED2_VARIANT_0979
#include "ped_mesh_family2_common.hlsli"
