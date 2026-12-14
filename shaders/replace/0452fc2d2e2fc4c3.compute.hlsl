// Hand-written HLSL replacement for 0452fc2d2e2fc4c3 (RAGE9 meshlet/cluster GPU
// frustum + prev-frame ViewProj Hi-Z + backface culling compute shader, triplet of 87bf9e3f/9f017d90).

#include "view_heap_layout.hlsli"
#define NATEZEE_CLUSTER_CLIP_TESTS 0
#define NATEZEE_CLUSTER_PREV_HIZ   1
#include "meshlet_cull_common.hlsli"
