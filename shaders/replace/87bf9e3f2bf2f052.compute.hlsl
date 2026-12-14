// Hand-written HLSL replacement for 87bf9e3f2bf2f052 (RAGE9 meshlet/cluster GPU
// frustum + sphere/clip-plane + Hi-Z + backface culling compute shader).

#include "view_heap_layout.hlsli"
#define NATEZEE_CLUSTER_CLIP_TESTS 1
#define NATEZEE_CLUSTER_PREV_HIZ   0
#include "meshlet_cull_common.hlsli"
