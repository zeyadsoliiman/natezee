// Hand-written HLSL replacement for 9f017d9011377efa (RAGE9 meshlet/cluster GPU
// frustum + Hi-Z + backface culling compute shader, twin of 87bf9e3f2bf2f052).

#include "view_heap_layout.hlsli"
#define NATEZEE_CLUSTER_CLIP_TESTS 0
#define NATEZEE_CLUSTER_PREV_HIZ   0
#include "meshlet_cull_common.hlsli"
