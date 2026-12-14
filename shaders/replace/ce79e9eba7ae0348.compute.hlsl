// ce79e9eba7ae0348, compute: CS_ShadowRenderTiledCascadesPPPC_9945271c_Wrapped.
// Wave64-exact HLSL replacement unlocking bug-free stock shadow_soft_shadows = high on RTX 4050.
//
// Structure & verification (mirroring 191ecaed66eea3b1.compute.hlsl v3):
// - 4-path unification: P1 (0x11a4..0x4820), P2 (0x4df4..0x853c), P3 (0x85e8..0xbbd0), and
//   P4 (0xc198..0xf788) share the exact same 47-sample cascade/depth-march body (verified
//   across all 383 semantic memory/sample/constant events). Path routing computes Group A
//   NdotL+0.01>=0 early-out, shared world position, and PPPC 4-plane convex volume test
//   (both inline 4-byte list when m90=true and 32-bit cluster bitmask loop when m90=false),
//   then assigns disjoint path_id in 0..3 so one top-level GroupMemoryBarrierWithGroupSync()
//   over groupshared wave_flags[16] (4 paths x 4 console 64-lane waves) is 100% Wave64-exact.
// - 27-branch v26 material switch (0x0484-0x0690) -> exact 32-entry MAT_FLAGS_LUT[v26].
// - 64-bit Barrett mod-9 (0x2880-0x2898) -> exact 32-bit x % 9u (drops Int64Ops).
// - Host-float arithmetic with rsq_safe on vector normalizations and mul_legacy_strict on
//   rcp/log2 consumers; only 7 multi-region view list words hoisted (0 live across barrier #1).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState samp_0 : register(s0, space0);           // 0x0, 0x00c00000, 0x18500000, 0
SamplerState samp_1 : register(s1, space0);           // 0x92, 0x00c00000, 0x14500000, 0
SamplerState samp_2 : register(s2, space0);           // 0x92, 0x00c00000, 0x14000000, 0
SamplerComparisonState samp_3 : register(s3, space0); // 0x3092, 0x00c00000, 0x18500000, 0
SamplerState samp_4 : register(s4, space0);           // 0x1b6, 0x00c00000, 0x14000000, 0

static const uint TITLE_SLOTS_END = TITLE_LIMIT;
static const uint MAX_BYTE = 2147483584u;
static const uint MAX_INDEX = 134217727u;

groupshared uint wave_flags[16];

uint table_base(uint t) { return t == 0u ? ud[1].x : ud[1].y; }
uint list_word(uint t, uint b) { return table_lists.Load(((table_base(t) + b) >> 5u) << 2u); }
uint view_shift(uint e) { return view_shifts.Load(min(e, 2097151u) << 2u); }

ByteAddressBuffer heap_bab(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Buffer<uint> heap_buffer(uint i) { Buffer<uint> r = ResourceDescriptorHeap[i]; return r; }
RWBuffer<float4> heap_rwbuffer(uint i) { RWBuffer<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_texture(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_texture_array(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4> heap_rwtexture(uint i) { RWTexture2D<float4> r = ResourceDescriptorHeap[i]; return r; }

uint2 cbv_at(uint e, uint off) {
    bool placed = (e >> 31u) != 0u;
    return uint2(min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT), (placed ? min((e << 4u) + off, MAX_BYTE) : off) >> 2u);
}
uint2 cbv_at_index(uint e, uint off) {
    bool placed = (e >> 31u) != 0u;
    return uint2(min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT), min((placed ? (e << 4u) : 0u) + (off & 0xfffffffcu), MAX_BYTE) >> 2u);
}
uint2 raw_const(uint e, uint sh, uint off) { return uint2(min(e, NULL_SLOT), (off + sh) >> 2u); }
uint2 raw_at(uint e, uint sh, uint off) {
    uint x = off + sh;
    return uint2(min(e, NULL_SLOT), min(x < sh ? off : x, MAX_BYTE) >> 2u);
}
uint view_dword(uint2 w, uint k) { return heap_bab(w.x).Load((w.y + k) << 2u); }
uint2 view_dword2(uint2 w, uint k) { return heap_bab(w.x).Load2((w.y + k) << 2u); }
uint3 view_dword3(uint2 w, uint k) { return heap_bab(w.x).Load3((w.y + k) << 2u); }
uint4 view_dword4(uint2 w, uint k) { return heap_bab(w.x).Load4((w.y + k) << 2u); }
uint2 raw_const_t(uint t, uint b, uint off) { uint e = list_word(t, b); return raw_const(e, view_shift(e), off); }

uint typed_x(uint e, uint i) { return heap_buffer(min(e, NULL_SLOT)).Load(min(i, MAX_INDEX)); }
uint typed_rw_x(uint e, uint i) { return asuint(heap_rwbuffer(min(e, NULL_SLOT))[min(i, MAX_INDEX)].x); }
void typed_rw_store(uint e, uint i, uint w) { heap_rwbuffer(min(e, NULL_SLOT))[min(i, MAX_INDEX)] = asfloat(uint4(w, w, w, w)); }

Texture2D<float4> tex(uint e) { return heap_texture(min(e, NULL_SLOT)); }
Texture2DArray<float4> tex_array(uint e) { return heap_texture_array(min(e, NULL_SLOT)); }
RWTexture2D<float4> rwtex(uint e) { return heap_rwtexture(min(e, NULL_SLOT)); }

float fadd(float a, float b) { return a + b; }
float fsub(float a, float b) { return a - b; }
float fmul(float a, float b) { return a * b; }
float fneg(float a) { return -a; }
float fmad(float a, float b, float c) { return mad(a, b, c); }
float mul_legacy(float a, float b) { return a * b; }
float mul_legacy_strict(float a, float b) { float p = a * b; return (a == 0.0f || b == 0.0f) ? 0.0f : p; }
float vmax(float a, float b) { return max(a, b); }
float vmin(float a, float b) { return min(a, b); }
float med3_f32(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }
float rcp_(float a) { return 1.0f / a; }
float rsq_safe(float a) { return a > 0.0f ? rsqrt(a) : 0.0f; }
float sqrt_(float a) { return sqrt(a); }
float exp2_(float a) { return exp2(a); }
float log2_(float a) { return log2(a); }
float trunc_(float a) { return trunc(a); }
float fract_(float a) { return frac(a); }
float sin_turns(float x) { float part = (x == 0.0f) ? x : x - round(x); float r = sin(part * 6.28318548f); return abs(part) == 0.5f ? 0.0f : r; }
float cos_turns(float x) { float part = (x == 0.0f) ? x : x - round(x); float r = cos(part * 6.28318548f); return abs(part) == 0.25f ? 0.0f : r; }
uint bfe_u32(uint a, uint off, uint w) { uint m = w >= 32u ? 0xffffffffu : ((1u << (w & 31u)) - 1u); return (a >> (off & 31u)) & m; }
uint med3_i32(uint a, uint b, uint c) { int ia = int(a), ib = int(b), ic = int(c); return uint(max(min(ia, ib), min(max(ia, ib), ic))); }

static const uint MAT_FLAGS_LUT[32] = {
    0x0u,     0x1u,     0x4u,     0x2u,     0x40u,    0x10u,    0x80u,    0x8u,
    0x1000u,  0x200u,   0x4000u,  0x8000u,  0x18000u, 0x5u,     0x8001u,  0x18001u,
    0x3u,     0x1001u,  0xcu,     0x2cu,    0xau,     0x422u,   0x622u,   0x240u,
    0x8040u,  0x8200u,  0x21000u, 0x21010u, 0x40000u, 0x2020u,  0x0u,     0x0u
};

bool test_one_volume(uint e_1_60, uint sh_1_60, uint idx, float3 p) {
    uint base = idx << 6u;
    uint4 p0 = view_dword4(raw_at(e_1_60, sh_1_60, base), 0u);
    if (!(0.0f <= fmad(asfloat(p0.x), p.x, fmad(asfloat(p0.y), p.y, fmad(asfloat(p0.z), p.z, asfloat(p0.w)))))) return false;
    uint4 p1 = view_dword4(raw_at(e_1_60, sh_1_60, base + 16u), 0u);
    if (!(0.0f <= fmad(asfloat(p1.x), p.x, fmad(asfloat(p1.y), p.y, fmad(asfloat(p1.z), p.z, asfloat(p1.w)))))) return false;
    uint4 p2 = view_dword4(raw_at(e_1_60, sh_1_60, base + 32u), 0u);
    if (!(0.0f <= fmad(asfloat(p2.x), p.x, fmad(asfloat(p2.y), p.y, fmad(asfloat(p2.z), p.z, asfloat(p2.w)))))) return false;
    uint4 p3 = view_dword4(raw_at(e_1_60, sh_1_60, base + 48u), 0u);
    return 0.0f <= fmad(asfloat(p3.x), p.x, fmad(asfloat(p3.y), p.y, fmad(asfloat(p3.z), p.z, asfloat(p3.w))));
}

// 0-ULP exact PPPC convex volume test (console 0x482c-0x4dcc & 0xbbdc-0xc170).
bool test_pppc_all(uint e_1_60, uint sh_1_60, uint s98_val, uint s99_val, bool inline_list, float3 p) {
    if (inline_list) {
        [unroll]
        for (uint k = 0u; k < 4u; k++) {
            uint vi = (s99_val >> (k * 8u)) & 0xffu;
            if (vi == 0xffu) return false;
            if (test_one_volume(e_1_60, sh_1_60, vi, p)) return true;
        }
        return false;
    }
    if (s99_val == 0u) return false;
    uint count = bfe_u32(s98_val, 5u, 9u);
    uint bsz = (count + 31u) >> 5u;
    uint mask = s99_val;
    [loop]
    while (mask != 0u) {
        uint b = firstbitlow(mask);
        uint start = b * bsz;
        uint end_i = min(start + bsz, count);
        if (int(start) >= int(end_i)) break;
        for (uint idx = start; int(idx) < int(end_i); idx++) {
            if (test_one_volume(e_1_60, sh_1_60, idx, p)) return true;
        }
        mask ^= (1u << (b & 31u));
    }
    return false;
}

[numthreads(256, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u, v4 = 0u, v5 = 0u, v6 = 0u, v7 = 0u, v8 = 0u, v9 = 0u, v10 = 0u, v11 = 0u, v12 = 0u, v13 = 0u, v14 = 0u, v15 = 0u, v16 = 0u, v17 = 0u, v18 = 0u, v19 = 0u, v20 = 0u, v21 = 0u, v22 = 0u, v23 = 0u, v24 = 0u, v25 = 0u, v26 = 0u, v27 = 0u, v28 = 0u, v29 = 0u, v30 = 0u, v31 = 0u, v32 = 0u, v33 = 0u, v34 = 0u, v35 = 0u, v36 = 0u, v37 = 0u, v38 = 0u, v39 = 0u, v40 = 0u, v41 = 0u, v42 = 0u, v43 = 0u, v44 = 0u, v45 = 0u, v46 = 0u, v47 = 0u, v48 = 0u, v49 = 0u, v50 = 0u, v51 = 0u, v52 = 0u, v53 = 0u, v54 = 0u, v55 = 0u, v56 = 0u, v57 = 0u, v58 = 0u, v59 = 0u, v60 = 0u, v61 = 0u, v62 = 0u, v63 = 0u, v64 = 0u, v65 = 0u, v66 = 0u, v67 = 0u;
    uint s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u, s7 = 0u, s8 = 0u, s9 = 0u, s10 = 0u, s11 = 0u, s12 = 0u, s13 = 0u, s14 = 0u, s15 = 0u, s16 = 0u, s17 = 0u, s18 = 0u, s19 = 0u, s20 = 0u, s21 = 0u, s22 = 0u, s23 = 0u, s24 = 0u, s25 = 0u, s26 = 0u, s27 = 0u, s28 = 0u, s29 = 0u, s30 = 0u, s31 = 0u, s32 = 0u, s33 = 0u, s34 = 0u, s35 = 0u, s36 = 0u, s37 = 0u, s38 = 0u, s39 = 0u, s40 = 0u, s41 = 0u, s42 = 0u, s43 = 0u, s44 = 0u, s45 = 0u, s46 = 0u, s47 = 0u, s48 = 0u, s49 = 0u, s50 = 0u, s51 = 0u, s52 = 0u, s53 = 0u, s54 = 0u, s55 = 0u, s62 = 0u, s63 = 0u, s64 = 0u, s65 = 0u, s66 = 0u, s67 = 0u, s68 = 0u, s69 = 0u, s70 = 0u, s71 = 0u, s76 = 0u, s77 = 0u, s80 = 0u, s81 = 0u, s82 = 0u, s83 = 0u, s94 = 0u, s95 = 0u, s98 = 0u, s99 = 0u, s104 = 0u;
    bool m0 = false, m2 = false, m8 = false, m10 = false, m12 = false, m14 = false, m16 = false, m18 = false, m20 = false, m22 = false, m24 = false, m26 = false, m28 = false, m30 = false, m32 = false, m34 = false, m40 = false, m42 = false, m44 = false, m46 = false, m48 = false, m50 = false, m54 = false, m60 = false, m66 = false, m78 = false, m80 = false, m82 = false, m84 = false, m86 = false, m88 = false, m90 = false, m96 = false;
    bool spill_m0 = false, spill_m4 = false;
    bool ex = true, vcc = false, scc = false, live = true, mark_tile = false, is_group_A = false;
    bool j_009e4 = false, j_00a20 = false, j_00a24 = false, j_00a6c = false, j_00a74 = false, j_00a80 = false, j_00a8c = false, j_00a90 = false, j_00de4 = false, j_00f54 = false, j_00f64 = false, j_00f6c = false, j_01010 = false, j_0101c = false, j_01078 = false, j_01080 = false, j_012e0 = false, j_01314 = false, j_01434 = false, j_01584 = false, j_015fc = false, j_01608 = false, j_01654 = false, j_016a8 = false, j_016fc = false, j_01b20 = false, j_01b44 = false, j_01b98 = false, j_01bfc = false, j_01c8c = false, j_01cc8 = false, j_01d8c = false, j_01d9c = false, j_02650 = false, j_0265c = false, j_026ac = false, j_0270c = false, j_02740 = false, j_02750 = false, j_027ac = false, j_02b78 = false, j_02b80 = false, j_02ba8 = false, j_02bb8 = false, j_02c80 = false, j_02ca8 = false, j_02cd8 = false, j_02cfc = false, j_02d24 = false, j_02d38 = false, j_02d64 = false, j_02d8c = false, j_02e00 = false, j_02e38 = false, j_02e94 = false, j_02f10 = false, j_02f6c = false, j_02fb0 = false, j_03024 = false, j_032ac = false, j_03394 = false, j_03480 = false, j_0356c = false, j_03674 = false, j_03770 = false, j_0386c = false, j_03968 = false, j_03a64 = false, j_03b60 = false, j_03c5c = false, j_03d40 = false, j_03d70 = false, j_03dc0 = false, j_03e94 = false, j_03f6c = false, j_04044 = false, j_04168 = false, j_0424c = false, j_04330 = false, j_04414 = false, j_044f8 = false, j_045dc = false, j_046c0 = false, j_04794 = false, j_047c0 = false, j_047e8 = false, j_0f78c = false, j_0f884 = false;
    uint heap0_slot = NULL_SLOT, path_id = 0u;

    if (gi < 16u) wave_flags[gi] = 0u;
    GroupMemoryBarrierWithGroupSync();

    // Prologue: tile word 1
    v0 = gi & 15u;
    v1 = gi >> 4u;
    {
        uint group = group_id.x + ud[1].w;
        uint2 w0 = cbv_at(list_word(1u, 0xc0u), 0u);
        uint c0_w = view_dword(w0, 0u);
        s98 = c0_w;
        uint k = (c0_w & 31u) << 3u;
        uint2 w1 = raw_const_t(1u, 0x20u, k);
        uint tile = typed_rw_x(list_word(0u, 0x780u), view_dword(w1, 0u) + group);
        s94 = (tile & 0xffu) << 4u;
        s104 = ((tile >> 8u) & 0xffu) << 4u;
        s82 = tile >> 16u;
    }

    // Multi-region view list words (only 7 dwords live across prologue + unified body; 0 live across barrier #1)
    uint e_0_140 = list_word(0u, 0x140u);
    uint e_0_540 = list_word(0u, 0x540u);
    uint e_1_80 = list_word(1u, 0x80u);
    uint e_1_e0 = list_word(1u, 0xe0u);
    uint e_1_120 = list_word(1u, 0x120u);
    uint sh_0_140 = view_shift(e_0_140);
    uint sh_1_80 = view_shift(e_1_80);

    if (live) {
        { uint2 w = raw_const(e_1_80, sh_1_80, 68u); uint2 q = view_dword2(w, 0u); v2 = q.x; v3 = q.y; } // 000104
        s7 = asuint(0.0f); // 000118
        if (ex) v0 = (s94 + v0); // 00011c
        if (ex) v1 = (s104 + v1); // 000120
        if (ex) v5 = asuint(float(v0)); // 000124
        if (ex) v6 = asuint(float(v1)); // 000128
        vcc = ex && (asfloat(v5)<asfloat(v2)); // 000130
        m0 = ex && (asfloat(v6)<asfloat(v3)); // 000134
        m0 = vcc && m0; scc = m0; // 00013c
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 000140
        j_0f884 = j_0f884 || (!ex); live = !(!ex); // 000144
    }
    if (live) {
        m90 = (((s82 & 0x1000u) == 0u) ? ex : false); // 000150-000170
        { uint _tw = (uint(asfloat(v2)) + 15u) >> 4u; uint _th = (uint(asfloat(v3)) + 15u) >> 4u; uint _idx = _tw * _th * 3u + (s104 >> 4u) * _tw + (s94 >> 4u); s99 = typed_rw_x(list_word(0u, 0x780u), _idx); } // 00017c-0001d0,000238
        if (ex) v28 = asuint(float(int(v0))); // 0001ec
        if (ex) v32 = asuint(float(int(v1))); // 0001f0
        if (ex) v22 = uint(asfloat(v28)); // 00020c
        if (ex) v23 = uint(asfloat(v32)); // 000210
        { uint2 w = raw_const(e_1_80, sh_1_80, 68u); uint4 q = view_dword4(w, 0u); s64=q.x; s65=q.y; s66=q.z; s67=q.w; } // 00022c
        s0 = s82 & 0x2004u; scc = (s0 != 0u); // 00023c
        if (ex) v2 = asuint(fadd(0.5f, asfloat(v28))); // 000244
        scc = (s0 == asuint(0.0f)); // 000248
        if (ex) v5 = asuint(fadd(0.5f, asfloat(v32))); // 00024c
        s83 = 0x40b84a12u; // 000250
        { uint2 w = cbv_at(e_1_e0, 32u); uint4 q = view_dword4(w, 0u); s68=q.x; s69=q.y; s70=q.z; s71=q.w; } // 00025c
        { uint2 w = cbv_at(e_1_120, 32u); uint4 q = view_dword4(w, 0u); s0=q.x; s1=q.y; s2=q.z; s3=q.w; } // 000264
        if (ex) { float4 t = tex(list_word(0u, 0x680u)).Load(int3(uint2(v22, v23), 0)); v37 = asuint(t.x); v38 = asuint(t.y); v39 = asuint(t.z); v40 = asuint(t.w); } // 00026c
        { uint2 w = cbv_at(e_1_120, 64u); uint2 q = view_dword2(w, 0u); s80=q.x; s81=q.y; } // 000278
        { uint2 w = cbv_at(e_1_e0, 0u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u); s8=q0.x;s9=q0.y;s10=q0.z;s11=q0.w;s12=q1.x;s13=q1.y;s14=q1.z;s15=q1.w; } // 000280
        if (ex) { float4 t = tex(list_word(0u, 0x3c0u)).Load(int3(uint2(v22, v23), 0)); v6 = asuint(t.w); } // 000288
        if (ex) { float4 t = tex(list_word(0u, 0x560u)).Load(int3(uint2(v22, v23), 0)); v18 = asuint(t.x); v19 = asuint(t.z); v20 = asuint(t.w); } // 000294
        if (ex) { float4 t = tex(e_0_540).Load(int3(uint2(v22, v23), 0)); v7 = asuint(t.x); } // 0002a0
        { uint2 w = cbv_at(e_1_120, 0u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u); s16=q0.x;s17=q0.y;s18=q0.z;s19=q0.w;s20=q1.x;s21=q1.y;s22=q1.z;s23=q1.w; } // 0002b0
        m88 = scc ? ex : false; // 0002b8
        { uint2 w = raw_const(e_0_140, sh_0_140, 308u); s95 = view_dword(w, 0u); } // 0002bc
        if (ex) { float4 t = tex(list_word(0u, 0x320u)).Load(int3(uint2(v22, v23), 0)); v11 = asuint(t.y); } // 0002c4
        if (ex) { float4 t = tex(list_word(0u, 0x440u)).Load(int3(uint2(v22, v23), 0)); v13 = asuint(t.y); v14 = asuint(t.z); v15 = asuint(t.w); } // 0002d0
        s3 = s82 & 0x8u; scc = (s3 != 0u); // 0002e0
        scc = (s3 == asuint(0.0f)); // 0002e4
        m96 = scc ? ex : false; // 0002e8
        if (ex) v3 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v38))); // 0002f0
        if (ex) v4 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v39))); // 0002f8
        if (ex) v8 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v40))); // 000300
        if (ex) v6 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v6))); // 00030c
        if (ex) v10 = asuint(fmad(asfloat(v18), 2.0f, -1.0f)); // 000318
        if (ex) v3 = uint(asfloat(v3)); // 000320
        if (ex) v4 = uint(asfloat(v4)); // 000324
        if (ex) v8 = uint(asfloat(v8)); // 000328
        if (ex) v6 = uint(asfloat(v6)); // 00032c
        if (ex) v3 = ((v4 << (0x8u & 31u)) | v3); // 000330
        if (ex) v4 = asuint(mul_legacy(asfloat(s67), asfloat(v5))); // 000338
        if (ex) v26 = (0x1fu & v6); // 00033c
        if (ex) v9 = (0xfffu & v3); // 000340
        if (ex) v8 = ((v8 << (0x10u & 31u)) | v3); // 000348
        if (ex) v3 = asuint(mul_legacy(asfloat(s66), asfloat(v2))); // 000350
        if (ex) v5 = asuint(float(v9)); // 000354
        if (ex) v2 = bfe_u32(v8, 0xcu, 0xcu); // 000358
        if (ex) v8 = asuint(fmad(asfloat(v3), 2.0f, -1.0f)); // 000360
        if (ex) v9 = asuint(fmad(asfloat(v4), -2.0f, 1.0f)); // 000368
        if (ex) v5 = asuint(fmad(asfloat(0x3a000801u), asfloat(v5), -1.0f)); // 000370
        if (ex) v2 = asuint(float(v2)); // 00037c
        if (ex) v8 = asuint(fadd(asfloat(s80), asfloat(v8))); // 000380
        if (ex) v9 = asuint(fadd(asfloat(s81), asfloat(v9))); // 000384
        if (ex) v17 = asuint(fsub(1.0f, abs(asfloat(v5)))); // 000388
        if (ex) v2 = asuint(fmad(asfloat(0x3a000801u), asfloat(v2), -1.0f)); // 000390
        if (ex) v8 = asuint(mul_legacy(asfloat(s19), asfloat(v8))); // 00039c
        if (ex) v9 = asuint(mul_legacy(asfloat(s23), asfloat(v9))); // 0003a0
        if (ex) v21 = asuint(fsub(asfloat(v17), abs(asfloat(v2)))); // 0003a4
        if (ex) v12 = asuint(mul_legacy(asfloat(s16), asfloat(v8))); // 0003ac
        if (ex) v16 = asuint(mul_legacy(asfloat(s17), asfloat(v8))); // 0003b0
        if (ex) v8 = asuint(mul_legacy(asfloat(s18), asfloat(v8))); // 0003b4
        vcc = ex && (0.0f<=asfloat(v2)); // 0003b8
        if (ex) v17 = asuint(saturate(vmax(fneg(asfloat(v21)), fneg(asfloat(v21))))); // 0003bc
        if (ex) v12 = asuint(fmad(asfloat(s20), asfloat(v9), asfloat(v12))); // 0003c4
        if (ex) v16 = asuint(fmad(asfloat(s21), asfloat(v9), asfloat(v16))); // 0003c8
        if (ex) v8 = asuint(fmad(asfloat(s22), asfloat(v9), asfloat(v8))); // 0003cc
        if (ex) v9 = (vcc ? asuint(fneg(asfloat(v17))) : v17); // 0003d0
        vcc = ex && (0.0f<=asfloat(v5)); // 0003d8
        if (ex) v27 = asuint(fsub(asfloat(v12), asfloat(s0))); // 0003dc
        if (ex) v24 = asuint(fsub(asfloat(v16), asfloat(s1))); // 0003e0
        if (ex) v16 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v19))); // 0003e4
        if (ex) v9 = asuint(fadd(asfloat(v9), asfloat(v2))); // 0003ec
        if (ex) v12 = (vcc ? asuint(fneg(asfloat(v17))) : v17); // 0003f0
        if (ex) v29 = asuint(mul_legacy(asfloat(s8), asfloat(v27))); // 0003f8
        if (ex) v31 = asuint(mul_legacy(asfloat(s9), asfloat(v27))); // 0003fc
        if (ex) v33 = asuint(mul_legacy(asfloat(s10), asfloat(v27))); // 000400
        if (ex) v2 = asuint(mul_legacy(asfloat(v9), asfloat(v9))); // 000404
        if (ex) v5 = asuint(fadd(asfloat(v12), asfloat(v5))); // 000408
        if (ex) v12 = asuint(fmad(asfloat(v18), asfloat(s83), asfloat(0xc0384a12u))); // 00040c
        if (ex) v17 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v20))); // 000418
        if (ex) v25 = asuint(fsub(asfloat(v8), asfloat(s2))); // 000420
        if (ex) v29 = asuint(fmad(asfloat(s12), asfloat(v24), asfloat(v29))); // 000424
        if (ex) v2 = asuint(fmad(asfloat(v5), asfloat(v5), asfloat(v2))); // 000428
        if (ex) v8 = asuint(mul_legacy(asfloat(v12), abs(asfloat(v10)))); // 00042c
        if (ex) v31 = asuint(fmad(asfloat(s13), asfloat(v24), asfloat(v31))); // 000434
        if (ex) v33 = asuint(fmad(asfloat(s14), asfloat(v24), asfloat(v33))); // 000438
        if (ex) v12 = uint(asfloat(v16)); // 00043c
        if (ex) v2 = asuint(fmad(asfloat(v21), asfloat(v21), asfloat(v2))); // 000440
        if (ex) v10 = uint(asfloat(v17)); // 000444
        if (ex) v29 = asuint(fmad(asfloat(s68), asfloat(v25), asfloat(v29))); // 000448
        if (ex) v31 = asuint(fmad(asfloat(s69), asfloat(v25), asfloat(v31))); // 00044c
        if (ex) v33 = asuint(fmad(asfloat(s70), asfloat(v25), asfloat(v33))); // 000450
        if (ex) v19 = asuint(rsq_safe(asfloat(v2))); // 000454
        if (ex) v2 = (0x7fffffffu & v7); // 00045c
        if (ex) v30 = ((v10 << (0x8u & 31u)) | v12); // 000464
        if (ex) v34 = asuint(mul_legacy(asfloat(s95), asfloat(v8))); // 00046c
        if (ex) v12 = asuint(0.0f); // 000470
        m0 = ex; // 000474
        if (ex) v7 = asuint(mul_legacy(asfloat(v5), asfloat(v19))); // 000478
        if (ex) v6 = asuint(mul_legacy(asfloat(v9), asfloat(v19))); // 00047c
        if (ex) v5 = asuint(mul_legacy(asfloat(v19), asfloat(v21))); // 000480
        if (ex) v12 = MAT_FLAGS_LUT[v26]; // 000484-000690 (27-branch switch -> 32-entry LUT)
        if (ex) v8 = asuint(float(int(v22))); // 000694
        if (ex) v9 = asuint(fadd(asfloat(s64), -1.0f)); // 000698
        if (ex) v10 = asuint(fadd(asfloat(s65), -1.0f)); // 0006a8
        if (ex) v35 = v15; // 0006b4
        if (ex) v37 = asuint(fsub(1.0f, asfloat(v37))); // 0006b8
        vcc = ex && (asfloat(v8)==asfloat(v9)); // 0006bc
        if (ex) v9 = uint(int(asfloat(v9))); // 0006c0
        if (ex) v17 = uint(int(asfloat(v10))); // 0006c4
        if (ex) v8 = asuint(fmul(fadd(asfloat(v8), 0.5f), 2.0f)); // 0006c8
        if (ex) v16 = (vcc ? asuint(fneg(asfloat(0x00000001u))) : 0x1u); // 0006d0
        if (ex) v20 = med3_i32(v23, asuint(0.0f), v17); // 0006d8
        if (ex) v8 = asuint(fmad(asfloat(v8), asfloat(s66), -1.0f)); // 0006e0
        if (ex) v19 = (v16 + v22); // 0006e8
        if (ex) v19 = med3_i32(v19, asuint(0.0f), v9); // 0006ec
        if (ex) v9 = med3_i32(v22, asuint(0.0f), v9); // 0006f4
        if (ex) { float4 t = tex(e_0_540).Load(int3(uint2(v19, v20), 0)); v19 = asuint(t.x); } // 000700
        if (ex) v20 = asuint(float(int(v23))); // 000708
        vcc = ex && (asfloat(v20)==asfloat(v10)); // 00070c
        if (ex) v21 = (vcc ? asuint(fneg(asfloat(0x00000001u))) : 0x1u); // 000710
        if (ex) v10 = (v21 + v23); // 000718
        vcc = ex && (v16!=v21); // 00071c
        if (ex) v10 = med3_i32(v10, asuint(0.0f), v17); // 000720
        if (ex) { float4 t = tex(e_0_540).Load(int3(uint2(v9, v10), 0)); v17 = asuint(t.x); } // 000728
        if (ex) v9 = asuint(fmul(fadd(asfloat(v20), 0.5f), 2.0f)); // 000738
        if (ex) v10 = asuint(fmul(float(int(v21)), 2.0f)); // 000740
        if (ex) v21 = (vcc ? asuint(-1.0f) : asuint(1.0f)); // 000748
        if (ex) v9 = asuint(fmad(fneg(asfloat(v9)), asfloat(s67), 1.0f)); // 000750
        { uint2 w = raw_const(e_1_80, sh_1_80, 8u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u); s8=q0.x;s9=q0.y;s10=q0.z;s11=q0.w;s12=q1.x;s13=q1.y;s14=q1.z;s15=q1.w; } // 00075c
        { uint2 w = raw_const(e_1_80, sh_1_80, 40u); uint4 q = view_dword4(w, 0u); s0=q.x; s1=q.y; s2=q.z; s3=q.w; } // 000764
        if (ex) v36 = asuint(fadd(asfloat(s9), 1.0f)); // 000770
        if (ex) v20 = asuint(fmad(asfloat(s11), asfloat(v9), asfloat(s12))); // 000778
        if (ex) v38 = asuint(fmad(asfloat(s14), asfloat(v9), asfloat(s15))); // 000780
        if (ex) v39 = asuint(fmad(asfloat(v9), asfloat(s1), asfloat(s2))); // 000788
        if (ex) v9 = asuint(fmad(fneg(asfloat(v10)), asfloat(s67), asfloat(v9))); // 000790
        if (ex) v10 = asuint(fmul(float(int(v16)), 2.0f)); // 000798
        if (ex) v2 = asuint(fsub(asfloat(v36), asfloat(v2))); // 0007a0
        if (ex) v40 = asuint(fmad(asfloat(s11), asfloat(v9), asfloat(s12))); // 0007a4
        if (ex) v41 = asuint(fmad(asfloat(s14), asfloat(v9), asfloat(s15))); // 0007ac
        if (ex) v42 = asuint(fmad(asfloat(v9), asfloat(s1), asfloat(s2))); // 0007b4
        if (ex) v10 = asuint(fmad(asfloat(s66), asfloat(v10), asfloat(v8))); // 0007bc
        if (ex) v2 = asuint(rcp_(asfloat(v2))); // 0007c4
        if (ex) v40 = asuint(fmad(asfloat(s10), asfloat(v8), asfloat(v40))); // 0007c8
        if (ex) v41 = asuint(fmad(asfloat(s13), asfloat(v8), asfloat(v41))); // 0007cc
        if (ex) v42 = asuint(fmad(asfloat(s0), asfloat(v8), asfloat(v42))); // 0007d0
        if (ex) v20 = asuint(fmad(asfloat(s10), asfloat(v10), asfloat(v20))); // 0007d4
        if (ex) v38 = asuint(fmad(asfloat(s13), asfloat(v10), asfloat(v38))); // 0007d8
        if (ex) v39 = asuint(fmad(asfloat(s0), asfloat(v10), asfloat(v39))); // 0007dc
        m10 = ex; // 0007e0
        if (ex) v2 = asuint(mul_legacy_strict(asfloat(s8), asfloat(v2))); // 0007e4
        if (ex) v9 = asuint(mul_legacy(asfloat(v2), asfloat(v24))); // 0007e8
        if (ex) v10 = asuint(mul_legacy(asfloat(v2), asfloat(v25))); // 0007ec
        if (ex) v8 = asuint(fsub(asfloat(v36), abs(asfloat(v19)))); // 0007f4
        if (ex) v8 = asuint(rcp_(asfloat(v8))); // 0007fc
        if (ex) v19 = asuint(mul_legacy_strict(asfloat(s8), asfloat(v8))); // 000800
        if (ex) v8 = asuint(mul_legacy(asfloat(v2), asfloat(v27))); // 000804
        if (ex) v38 = asuint(fmad(asfloat(v38), asfloat(v19), fneg(asfloat(v9)))); // 000808
        if (ex) v20 = asuint(fmad(asfloat(v20), asfloat(v19), fneg(asfloat(v8)))); // 000810
        if (ex) v19 = asuint(fmad(asfloat(v39), asfloat(v19), fneg(asfloat(v10)))); // 000818
        if (ex) v17 = asuint(fsub(asfloat(v36), abs(asfloat(v17)))); // 000824
        if (ex) v17 = asuint(rcp_(asfloat(v17))); // 00082c
        if (ex) v17 = asuint(mul_legacy_strict(asfloat(s8), asfloat(v17))); // 000830
        if (ex) v39 = asuint(fmad(asfloat(v42), asfloat(v17), fneg(asfloat(v10)))); // 000834
        if (ex) v40 = asuint(fmad(asfloat(v40), asfloat(v17), fneg(asfloat(v8)))); // 00083c
        if (ex) v17 = asuint(fmad(asfloat(v41), asfloat(v17), fneg(asfloat(v9)))); // 000844
        if (ex) v41 = asuint(mul_legacy(asfloat(v39), asfloat(v38))); // 00084c
        if (ex) v41 = asuint(fmad(asfloat(v17), asfloat(v19), fneg(asfloat(v41)))); // 000850
        if (ex) v19 = asuint(mul_legacy(asfloat(v40), asfloat(v19))); // 000858
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v20))); // 00085c
        if (ex) v19 = asuint(fmad(asfloat(v39), asfloat(v20), fneg(asfloat(v19)))); // 000860
        if (ex) v17 = asuint(fmad(asfloat(v40), asfloat(v38), fneg(asfloat(v17)))); // 000868
        if (ex) v38 = (0x80u & v12); // 000870
        if (ex) v16 = asuint(mul_legacy(asfloat(v19), asfloat(v19))); // 000878
        if (ex) v16 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v16))); // 00087c
        if (ex) v16 = asuint(fmad(asfloat(v17), asfloat(v17), asfloat(v16))); // 000880
        if (ex) v16 = asuint(rsq_safe(asfloat(v16))); // 000884
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v21))); // 000888
        if (ex) v20 = asuint(mul_legacy(asfloat(v16), asfloat(v19))); // 00088c
        if (ex) v19 = asuint(mul_legacy(asfloat(v16), asfloat(v41))); // 000890
        if (ex) v17 = asuint(mul_legacy(asfloat(v16), asfloat(v17))); // 000894
        if (ex) v21 = asuint(mul_legacy(asfloat(v20), asfloat(v20))); // 000898
        if (ex) v21 = asuint(fmad(asfloat(v19), asfloat(v19), asfloat(v21))); // 00089c
        if (ex) v21 = asuint(fmad(asfloat(v17), asfloat(v17), asfloat(v21))); // 0008a0
        if (ex) v21 = asuint(rsq_safe(asfloat(v21))); // 0008a4
        if (ex) v19 = asuint(mul_legacy(asfloat(v19), asfloat(v21))); // 0008a8
        if (ex) v16 = asuint(mul_legacy(asfloat(v20), asfloat(v21))); // 0008ac
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v21))); // 0008b0
        ex = ex && (asuint(0.0f)==v38); // 0008b4
        j_01080 = j_01080 || (!ex); live = !(!ex); // 0008b8
    }
    if (live) {
        if (ex) v20 = (0x2400u & v12); // 0008bc
        m28 = ex; // 0008c4
        ex = ex && (asuint(0.0f)==v20); // 0008c8
        j_00a90 = j_00a90 || (!ex); live = !(!ex); // 0008cc
    }
    if (live) {
        if (ex) v14 = (0x5u & v12); // 0008d0
        if (ex) v13 = asuint(0.0f); // 0008d4
        m12 = ex; // 0008d8
        ex = ex && (0x5u!=v14); // 0008dc
        j_00a8c = j_00a8c || (!ex); live = !(!ex); // 0008e0
    }
    if (live) {
        if (ex) v13 = (0x8001u & v12); // 0008e4
        if (ex) v14 = (0x3u & v12); // 0008ec
        if (ex) v18 = (0x1001u & v12); // 0008f0
        m2 = ex && (0x8001u==v13); // 0008f8
        vcc = ex && (0x3u==v14); // 000904
        m0 = ex && (0x1001u==v18); // 000908
        if (ex) v13 = asuint(0.0f); // 000914
        m2 = m2 || vcc; scc = m2; // 000918
        m0 = m0 || m2; scc = m0; // 00091c
        m0 = (m0 != true); scc = m0; // 000920
        { bool t = m0; m2 = ex; ex = ex && t; scc = ex; } // 000924
        j_00a8c = j_00a8c || (!ex); live = !(!ex); // 000928
    }
    if (live) {
        if (ex) v13 = (0xcu & v12); // 00092c
        m14 = ex; // 000930
        ex = ex && (0xcu==v13); // 000934
        if (ex) v13 = (0x10u | v12); // 000938
        vcc = ex && (0.0f<asfloat(v15)); // 00093c
        if (ex) v14 = (vcc ? v13 : v12); // 000940
        ex = m14 && !ex; scc = ex; // 000944
        j_00a80 = j_00a80 || (!ex); live = !(!ex); // 000948
    }
    if (live) {
        if (ex) v13 = (0xau & v12); // 00094c
        m16 = ex; // 000950
        ex = ex && (0xau==v13); // 000954
        if (ex) v13 = (0x10u | v12); // 000958
        vcc = ex && (0.0f<asfloat(v15)); // 00095c
        if (ex) v14 = (vcc ? v13 : v12); // 000960
        ex = m16 && !ex; scc = ex; // 000964
        j_00a80 = j_00a80 || (!ex); live = !(!ex); // 000968
    }
    if (live) {
        if (ex) v14 = (0x8040u & v12); // 00096c
        if (ex) v13 = asuint(0.0f); // 000974
        m18 = ex; // 000978
        ex = ex && (0x8040u!=v14); // 00097c
        j_00a74 = j_00a74 || (!ex); live = !(!ex); // 000984
    }
    if (live) {
        if (ex) v13 = (0x1000u & v12); // 000988
        m20 = ex; // 000990
        ex = ex && (asuint(0.0f)==v13); // 000994
        j_00a24 = j_00a24 || (!ex); live = !(!ex); // 000998
    }
    if (live) {
        if (ex) v13 = (0x10u & v12); // 00099c
        m22 = ex; // 0009a0
        ex = ex && (asuint(0.0f)==v13); // 0009a4
        j_009e4 = j_009e4 || (!ex); live = !(!ex); // 0009a8
    }
    if (live) {
        if (ex) v18 = (0x4201u & v12); // 0009ac
        if (ex) v13 = asuint(0.0f); // 0009b4
        if (ex) v14 = v12; // 0009b8
        m24 = ex; // 0009bc
        ex = ex && (asuint(0.0f)==v18); // 0009c0
        vcc = ex && (asuint(0.0f)!=v12); // 0009c4
        m0 = ex && (0.0f<asfloat(v15)); // 0009c8
        if (ex) v14 = (0x10u | v12); // 0009d0
        vcc = m0 && vcc; scc = vcc; // 0009d4
        if (ex) v13 = (vcc ? v15 : asuint(0.0f)); // 0009d8
        if (ex) v14 = (vcc ? v14 : v12); // 0009dc
        ex = m24; // 0009e0
    }
    live = live || j_009e4; // 0009e4
    if (live) {
        ex = m22 && !ex; scc = ex; // 0009e4
        j_00a20 = j_00a20 || (!ex); live = !(!ex); // 0009e8
    }
    if (live) {
        m0 = ex; // 0009ec
        ex = ex && (0x1bu==v26); // 0009f0
        if (ex) v13 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v15))); // 0009f4
        if (ex) v13 = uint(asfloat(v13)); // 0009fc
        if (ex) v13 = bfe_u32(v13, 0x4u, 0x4u); // 000a00
        if (ex) v13 = asuint(float(v13 & 0xffu)); // 000a08
        if (ex) v35 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(v13))); // 000a0c
        ex = m0; // 000a14
        if (ex) v14 = v12; // 000a18
        if (ex) v13 = v35; // 000a1c
    }
    live = live || j_00a20; // 000a20
    if (live) {
        ex = m22; // 000a20
    }
    live = live || j_00a24; // 000a24
    if (live) {
        ex = m20 && !ex; scc = ex; // 000a24
        j_00a6c = j_00a6c || (!ex); live = !(!ex); // 000a28
    }
    if (live) {
        if (ex) v14 = (0x20010u & v12); // 000a2c
        if (ex) v13 = asuint(0.0f); // 000a34
        m0 = ex; // 000a38
        ex = ex && (0x20010u==v14); // 000a3c
        if (ex) v13 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v15))); // 000a44
        if (ex) v13 = uint(asfloat(v13)); // 000a4c
        if (ex) v13 = bfe_u32(v13, 0x4u, 0x4u); // 000a50
        if (ex) v13 = asuint(float(v13 & 0xffu)); // 000a58
        if (ex) v13 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(v13))); // 000a5c
        ex = m0; // 000a64
        if (ex) v14 = v12; // 000a68
    }
    live = live || j_00a6c; // 000a6c
    if (live) {
        ex = m20; // 000a6c
        if (ex) v12 = v14; // 000a70
    }
    live = live || j_00a74; // 000a74
    if (live) {
        ex = m18; // 000a74
        if (ex) v14 = v12; // 000a78
        if (ex) v35 = v13; // 000a7c
    }
    live = live || j_00a80; // 000a80
    if (live) {
        ex = m14; // 000a80
        if (ex) v12 = v14; // 000a84
        if (ex) v13 = v35; // 000a88
    }
    live = live || j_00a8c; // 000a8c
    if (live) {
        ex = m12; // 000a8c
    }
    live = live || j_00a90; // 000a90
    if (live) {
        ex = m28 && !ex; scc = ex; // 000a90
        j_01078 = j_01078 || (!ex); live = !(!ex); // 000a94
    }
    if (live) {
        if (ex) v15 = asuint(float(v23)); // 000ab0
        if (ex) v20 = asuint(float(v22)); // 000ab4
        if (ex) v39 = (0x2000u & v12); // 000ab8
        if (ex) v20 = asuint(fmad(asfloat(s64), asfloat(v15), asfloat(v20))); // 000ac0
        if (ex) v15 = uint(asfloat(v20)); // 000ac4
        if (ex) v20 = (v15 >> (0x5u & 31u)); // 000ac8
        if (ex) v15 = (0x1u << (v15 & 31u)); // 000acc
        if (ex) { float4 t = tex(list_word(0u, 0x480u)).Load(int3(uint2(v22, v23), 0)); v44 = asuint(t.x); v45 = asuint(t.y); v46 = asuint(t.z); v47 = asuint(t.w); } // 000ad8
        m24 = ex; // 000ae8
        if (ex) v48 = typed_x(list_word(0u, 0xa0u), v20); // 000aec
        if (ex) { float4 t = tex(list_word(0u, 0x740u)).Load(int3(uint2(v22, v23), 0)); v40 = asuint(t.x); v41 = asuint(t.y); v42 = asuint(t.z); v43 = asuint(t.w); } // 000af4
        if (ex) v20 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v44))); // 000b04
        if (ex) v21 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v45))); // 000b0c
        if (ex) v35 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v46))); // 000b14
        if (ex) v15 = (v15 & v48); // 000b20
        if (ex) v20 = uint(asfloat(v20)); // 000b24
        if (ex) v21 = uint(asfloat(v21)); // 000b28
        if (ex) v35 = uint(asfloat(v35)); // 000b2c
        if (ex) v20 = ((v21 << (0x8u & 31u)) | v20); // 000b30
        if (ex) v21 = ((v35 << (0x10u & 31u)) | v20); // 000b38
        if (ex) v20 = (0xfffu & v20); // 000b40
        if (ex) v21 = bfe_u32(v21, 0xcu, 0xcu); // 000b48
        if (ex) v20 = asuint(float(v20)); // 000b50
        if (ex) v21 = asuint(float(v21)); // 000b54
        if (ex) v20 = asuint(fmad(asfloat(0x3a000801u), asfloat(v20), -1.0f)); // 000b58
        if (ex) v21 = asuint(fmad(asfloat(0x3a000801u), asfloat(v21), -1.0f)); // 000b64
        if (ex) v35 = asuint(fsub(1.0f, abs(asfloat(v20)))); // 000b70
        vcc = ex && (0.0f<=asfloat(v21)); // 000b78
        if (ex) v44 = asuint(fsub(asfloat(v35), abs(asfloat(v21)))); // 000b7c
        if (ex) v35 = asuint(saturate(vmax(fneg(asfloat(v44)), fneg(asfloat(v44))))); // 000b84
        if (ex) v38 = (vcc ? asuint(fneg(asfloat(v35))) : v35); // 000b8c
        vcc = ex && (0.0f<=asfloat(v20)); // 000b94
        if (ex) v38 = asuint(fadd(asfloat(v38), asfloat(v21))); // 000b98
        if (ex) v35 = (vcc ? asuint(fneg(asfloat(v35))) : v35); // 000b9c
        if (ex) v21 = asuint(mul_legacy(asfloat(v38), asfloat(v38))); // 000ba4
        if (ex) v20 = asuint(fadd(asfloat(v35), asfloat(v20))); // 000ba8
        if (ex) v35 = asuint(fsub(1.0f, asfloat(v47))); // 000bac
        if (ex) v21 = asuint(fmad(asfloat(v20), asfloat(v20), asfloat(v21))); // 000bb0
        if (ex) v21 = asuint(fmad(asfloat(v44), asfloat(v44), asfloat(v21))); // 000bb4
        if (ex) v45 = asuint(rsq_safe(asfloat(v21))); // 000bb8
        if (ex) v21 = asuint(mul_legacy(asfloat(v20), asfloat(v45))); // 000bbc
        if (ex) v38 = asuint(mul_legacy(asfloat(v38), asfloat(v45))); // 000bc0
        if (ex) v20 = asuint(mul_legacy(asfloat(v45), asfloat(v44))); // 000bc4
        ex = ex && (asuint(0.0f)==v39); // 000bc8
        j_00f6c = j_00f6c || (!ex); live = !(!ex); // 000bcc
    }
    if (live) {
        if (ex) v39 = (v12 >> (0xau & 31u)); // 000bd0
        if (ex) v44 = asuint(0.0f); // 000bd4
        m26 = ex; // 000bd8
        if (ex) v43 = (0x1u & v39); // 000be0
        if (ex) v39 = asuint(0.0f); // 000be4
        ex = ex && (0x1u==v43); // 000be8
        j_00f64 = j_00f64 || (!ex); live = !(!ex); // 000bec
    }
    if (live) {
        if (ex) v18 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v18))); // 000bf0
        if (ex) v34 = asuint(0.0f); // 000c00
        if (ex) v47 = asuint(1.0f); // 000c04
        if (ex) v50 = v5; // 000c08
        if (ex) v18 = uint(asfloat(v18)); // 000c0c
        if (ex) v51 = v6; // 000c10
        if (ex) v49 = v34; // 000c14
        if (ex) v46 = v47; // 000c18
        if (ex) v45 = v47; // 000c1c
        if (ex) v39 = bfe_u32(v18, 0x6u, 0x1u); // 000c20
        if (ex) v18 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v40))); // 000c28
        if (ex) v40 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v41))); // 000c30
        if (ex) v48 = v34; // 000c38
        if (ex) v44 = v34; // 000c3c
        if (ex) v43 = v34; // 000c40
        if (ex) v18 = uint(asfloat(v18)); // 000c44
        if (ex) v40 = uint(asfloat(v40)); // 000c48
        if (ex) v52 = v7; // 000c4c
        m30 = ex; // 000c50
        if (ex) v41 = (v40 << (0x8u & 31u)); // 000c54
        if (ex) v41 = ((v41 & 0x700u) | v18); // 000c58
        if (ex) v18 = (0x8u & v40); // 000c64
        if (ex) v40 = v34; // 000c68
        vcc = ex && (asuint(0.0f)==v18); // 000c6c
        if (ex) v18 = (vcc ? v42 : asuint(0.0f)); // 000c70
        ex = ex && (0x7ffu!=v41); // 000c74
        j_00de4 = j_00de4 || (!ex); live = !(!ex); // 000c7c
    }
    if (live) {
        if (ex) v50 = v5; // 000c88
        if (ex) v51 = v6; // 000c8c
        if (ex) v52 = v7; // 000c90
        m32 = ex; // 000c94
        if (ex) { uint2 w = raw_at(list_word(0u, 0x1e0u), view_shift(list_word(0u, 0x1e0u)), (v41 * 32u)); uint3 q = view_dword3(w, 0u); v53=q.x; v54=q.y; v55=q.z; } // 000c9c
        if (ex) { uint2 w = raw_at(list_word(0u, 0x1e0u), view_shift(list_word(0u, 0x1e0u)), (v41 * 32u + 12u)); uint3 q = view_dword3(w, 0u); v43=q.x; v44=q.y; v45=q.z; } // 000ca4
        if (ex) v34 = asuint(mul_legacy(asfloat(v54), asfloat(v44))); // 000cb0
        if (ex) v34 = asuint(fmad(asfloat(v53), asfloat(v43), asfloat(v34))); // 000cb4
        if (ex) v34 = asuint(fmad(asfloat(v55), asfloat(v45), asfloat(v34))); // 000cb8
        if (ex) v40 = asuint(fmad(asfloat(v44), fneg(asfloat(v34)), asfloat(v54))); // 000cbc
        if (ex) v47 = asuint(fmad(asfloat(v43), fneg(asfloat(v34)), asfloat(v53))); // 000cc4
        if (ex) v34 = asuint(fmad(asfloat(v45), fneg(asfloat(v34)), asfloat(v55))); // 000ccc
        if (ex) v46 = asuint(mul_legacy(asfloat(v40), asfloat(v40))); // 000cd4
        if (ex) v46 = asuint(fmad(asfloat(v47), asfloat(v47), asfloat(v46))); // 000cd8
        if (ex) v46 = asuint(fmad(asfloat(v34), asfloat(v34), asfloat(v46))); // 000cdc
        if (ex) v49 = asuint(rsq_safe(asfloat(v46))); // 000ce0
        if (ex) v46 = asuint(mul_legacy(asfloat(v47), asfloat(v49))); // 000ce4
        if (ex) v47 = asuint(mul_legacy(asfloat(v45), asfloat(v53))); // 000ce8
        if (ex) v48 = asuint(mul_legacy(asfloat(v40), asfloat(v49))); // 000cec
        if (ex) v40 = asuint(mul_legacy(asfloat(v34), asfloat(v49))); // 000cf0
        if (ex) v34 = asuint(mul_legacy(asfloat(v44), asfloat(v55))); // 000cf4
        if (ex) v47 = asuint(fmad(asfloat(v43), asfloat(v55), fneg(asfloat(v47)))); // 000cf8
        if (ex) v34 = asuint(fmad(asfloat(v45), asfloat(v54), fneg(asfloat(v34)))); // 000d00
        if (ex) v54 = asuint(mul_legacy(asfloat(v43), asfloat(v54))); // 000d08
        if (ex) v49 = asuint(mul_legacy(asfloat(v47), asfloat(v47))); // 000d0c
        if (ex) v53 = asuint(fmad(asfloat(v44), asfloat(v53), fneg(asfloat(v54)))); // 000d10
        if (ex) v49 = asuint(fmad(asfloat(v34), asfloat(v34), asfloat(v49))); // 000d18
        if (ex) v49 = asuint(fmad(asfloat(v53), asfloat(v53), asfloat(v49))); // 000d1c
        if (ex) v54 = asuint(rsq_safe(asfloat(v49))); // 000d20
        if (ex) v49 = asuint(mul_legacy(asfloat(v34), asfloat(v54))); // 000d24
        if (ex) v47 = asuint(mul_legacy(asfloat(v47), asfloat(v54))); // 000d28
        if (ex) v34 = asuint(mul_legacy(asfloat(v53), asfloat(v54))); // 000d2c
        ex = ex && (1.0f>asfloat(v42)); // 000d30
        j_00de4 = j_00de4 || (!ex); live = !(!ex); // 000d34
    }
    if (live) {
        { uint2 w = cbv_at(list_word(0u, 0x840u), 56u); uint2 q = view_dword2(w, 0u); s34=q.x; s35=q.y; } // 000d38
        s40 = asuint(0.0f); // 000d48
        s41 = 0xc00000u; // 000d4c
        s42 = 0x18500000u; // 000d54
        s43 = asuint(0.0f); // 000d5c
        if (ex) v42 = asuint(fsub(1.0f, asfloat(v42))); // 000d60
        if (ex) v50 = asuint(mul_legacy(asfloat(s35), asfloat(v13))); // 000d68
        if (ex) v51 = asuint(mul_legacy(asfloat(s35), asfloat(v14))); // 000d6c
        if (ex) { float4 t = tex(list_word(0u, 0x2c0u)).SampleLevel(samp_0, float2(asfloat(v50), asfloat(v51)), 0.0f); v50 = asuint(t.x); v51 = asuint(t.y); } // 000d70
        if (ex) v51 = asuint(fmad(asfloat(v51), 2.0f, -1.0f)); // 000d80
        if (ex) v50 = asuint(fmad(asfloat(v50), 2.0f, -1.0f)); // 000d88
        if (ex) v51 = asuint(mul_legacy(asfloat(s34), asfloat(v51))); // 000d90
        if (ex) v50 = asuint(mul_legacy(asfloat(s34), asfloat(v50))); // 000d94
        if (ex) v52 = asuint(mul_legacy(asfloat(v51), asfloat(v47))); // 000d98
        if (ex) v53 = asuint(mul_legacy(asfloat(v51), asfloat(v49))); // 000d9c
        if (ex) v51 = asuint(mul_legacy(asfloat(v51), asfloat(v34))); // 000da0
        if (ex) v52 = asuint(fmad(asfloat(v50), asfloat(v48), asfloat(v52))); // 000da4
        if (ex) v53 = asuint(fmad(asfloat(v50), asfloat(v46), asfloat(v53))); // 000da8
        if (ex) v51 = asuint(fmad(asfloat(v50), asfloat(v40), asfloat(v51))); // 000dac
        if (ex) v54 = asuint(fmad(asfloat(v52), asfloat(v42), asfloat(v6))); // 000db0
        if (ex) v50 = asuint(fmad(asfloat(v53), asfloat(v42), asfloat(v7))); // 000db8
        if (ex) v42 = asuint(fmad(asfloat(v51), asfloat(v42), asfloat(v5))); // 000dc0
        if (ex) v52 = asuint(mul_legacy(asfloat(v54), asfloat(v54))); // 000dc8
        if (ex) v52 = asuint(fmad(asfloat(v50), asfloat(v50), asfloat(v52))); // 000dcc
        if (ex) v52 = asuint(fmad(asfloat(v42), asfloat(v42), asfloat(v52))); // 000dd0
        if (ex) v53 = asuint(rsq_safe(asfloat(v52))); // 000dd4
        if (ex) v52 = asuint(mul_legacy(asfloat(v50), asfloat(v53))); // 000dd8
        if (ex) v51 = asuint(mul_legacy(asfloat(v54), asfloat(v53))); // 000ddc
        if (ex) v50 = asuint(mul_legacy(asfloat(v42), asfloat(v53))); // 000de0
    }
    live = live || j_00de4; // 000de4
    if (live) {
        ex = m30; // 000de4
        if (ex) v38 = asuint(fsub(asfloat(v38), asfloat(v51))); // 000de8
        if (ex) v21 = asuint(fsub(asfloat(v21), asfloat(v52))); // 000dec
        if (ex) v20 = asuint(fsub(asfloat(v20), asfloat(v50))); // 000df0
        m0 = ex && (0x7ffu!=v41); // 000df4
        vcc = ex && (asfloat(0x3ca0a0a1u)<asfloat(v18)); // 000e00
        if (ex) v51 = asuint(fmad(asfloat(v38), asfloat(v35), asfloat(v51))); // 000e08
        if (ex) v52 = asuint(fmad(asfloat(v21), asfloat(v35), asfloat(v52))); // 000e0c
        if (ex) v50 = asuint(fmad(asfloat(v20), asfloat(v35), asfloat(v50))); // 000e10
        if (ex) v41 = (0x1u | v12); // 000e14
        m0 = vcc && m0; scc = m0; // 000e18
        if (ex) v21 = asuint(mul_legacy(asfloat(v51), asfloat(v51))); // 000e1c
        if (ex) v21 = asuint(fmad(asfloat(v52), asfloat(v52), asfloat(v21))); // 000e20
        if (ex) v21 = asuint(fmad(asfloat(v50), asfloat(v50), asfloat(v21))); // 000e24
        if (ex) v20 = asuint(rsq_safe(asfloat(v21))); // 000e28
        if (ex) v21 = asuint(mul_legacy(asfloat(v20), asfloat(v52))); // 000e2c
        if (ex) v38 = asuint(mul_legacy(asfloat(v20), asfloat(v51))); // 000e30
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v50))); // 000e34
        { bool t = m0; m12 = ex; ex = ex && t; scc = ex; } // 000e38
        j_00f54 = j_00f54 || (!ex); live = !(!ex); // 000e3c
    }
    if (live) {
        if (ex) v14 = asuint(fmad(asfloat(v14), 2.0f, -1.0f)); // 000e40
        if (ex) v13 = asuint(fmad(asfloat(v13), 2.0f, -1.0f)); // 000e48
        { uint2 w = cbv_at(list_word(0u, 0x840u), 80u); uint4 q = view_dword4(w, 0u); s0=q.x; s1=q.y; s2=q.z; s3=q.w; } // 000e54
        if (ex) v41 = (0x805u | v12); // 000e5c
        { uint2 w = cbv_at(list_word(0u, 0x840u), 64u); s9 = view_dword(w, 0u); } // 000e64
        if (ex) v37 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 000e6c
        if (ex) v42 = asuint(mul_legacy(asfloat(v48), asfloat(v13))); // 000e70
        if (ex) v12 = asuint(mul_legacy(asfloat(v46), asfloat(v13))); // 000e74
        if (ex) v37 = asuint(fmad(asfloat(v13), asfloat(v13), asfloat(v37))); // 000e78
        if (ex) v42 = asuint(fmad(asfloat(v47), asfloat(v14), asfloat(v42))); // 000e7c
        if (ex) v13 = asuint(mul_legacy(asfloat(v40), asfloat(v13))); // 000e80
        if (ex) v12 = asuint(fmad(asfloat(v49), asfloat(v14), asfloat(v12))); // 000e84
        if (ex) v37 = asuint(sqrt_(asfloat(v37))); // 000e88
        if (ex) v46 = asuint(mul_legacy(asfloat(v42), asfloat(v42))); // 000e8c
        if (ex) v13 = asuint(fmad(asfloat(v34), asfloat(v14), asfloat(v13))); // 000e90
        if (ex) v46 = asuint(fmad(asfloat(v12), asfloat(v12), asfloat(v46))); // 000e94
        if (ex) v37 = asuint(saturate(mul_legacy(asfloat(s0), asfloat(v37)))); // 000e9c
        if (ex) v46 = asuint(fmad(asfloat(v13), asfloat(v13), asfloat(v46))); // 000ea4
        if (ex) v37 = asuint(log2_(asfloat(v37))); // 000ea8
        if (ex) v14 = asuint(rsq_safe(asfloat(v46))); // 000eac
        if (ex) v37 = asuint(mul_legacy_strict(asfloat(s2), asfloat(v37))); // 000eb0
        if (ex) v12 = asuint(fmad(fneg(asfloat(v12)), asfloat(v14), fneg(asfloat(v43)))); // 000eb4
        if (ex) v37 = asuint(exp2_(asfloat(v37))); // 000ebc
        if (ex) v13 = asuint(fmad(fneg(asfloat(v13)), asfloat(v14), fneg(asfloat(v45)))); // 000ec0
        if (ex) v34 = asuint(mul_legacy(asfloat(s1), asfloat(v12))); // 000ec8
        if (ex) v43 = asuint(fmad(asfloat(s1), asfloat(v12), asfloat(v43))); // 000ecc
        if (ex) v12 = asuint(fmad(fneg(asfloat(v42)), asfloat(v14), fneg(asfloat(v44)))); // 000ed0
        if (ex) v14 = asuint(mul_legacy(asfloat(s1), asfloat(v13))); // 000ed8
        if (ex) v45 = asuint(fmad(asfloat(s1), asfloat(v13), asfloat(v45))); // 000edc
        if (ex) v43 = asuint(fmad(fneg(asfloat(v37)), asfloat(v34), asfloat(v43))); // 000ee0
        if (ex) v34 = asuint(mul_legacy(asfloat(s1), asfloat(v12))); // 000ee8
        if (ex) v44 = asuint(fmad(asfloat(s1), asfloat(v12), asfloat(v44))); // 000eec
        if (ex) v45 = asuint(fmad(fneg(asfloat(v37)), asfloat(v14), asfloat(v45))); // 000ef0
        if (ex) v44 = asuint(fmad(fneg(asfloat(v37)), asfloat(v34), asfloat(v44))); // 000ef8
        if (ex) v37 = s9; // 000f00
        if (ex) v12 = asuint(mul_legacy(asfloat(v44), asfloat(v44))); // 000f04
        if (ex) v12 = asuint(fmad(asfloat(v43), asfloat(v43), asfloat(v12))); // 000f08
        if (ex) v12 = asuint(fmad(asfloat(v45), asfloat(v45), asfloat(v12))); // 000f0c
        if (ex) v12 = asuint(rsq_safe(asfloat(v12))); // 000f10
        if (ex) v13 = asuint(fmad(asfloat(v43), asfloat(v12), fneg(asfloat(v7)))); // 000f14
        if (ex) v7 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v7))); // 000f1c
        if (ex) v13 = asuint(fmad(asfloat(v44), asfloat(v12), fneg(asfloat(v6)))); // 000f20
        if (ex) v12 = asuint(fmad(asfloat(v45), asfloat(v12), fneg(asfloat(v5)))); // 000f28
        if (ex) v6 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v6))); // 000f30
        if (ex) v5 = asuint(fmad(asfloat(v12), asfloat(v18), asfloat(v5))); // 000f34
        if (ex) v14 = asuint(mul_legacy(asfloat(v6), asfloat(v6))); // 000f38
        if (ex) v14 = asuint(fmad(asfloat(v7), asfloat(v7), asfloat(v14))); // 000f3c
        if (ex) v14 = asuint(fmad(asfloat(v5), asfloat(v5), asfloat(v14))); // 000f40
        if (ex) v12 = asuint(rsq_safe(asfloat(v14))); // 000f44
        if (ex) v7 = asuint(mul_legacy(asfloat(v7), asfloat(v12))); // 000f48
        if (ex) v6 = asuint(mul_legacy(asfloat(v6), asfloat(v12))); // 000f4c
        if (ex) v5 = asuint(mul_legacy(asfloat(v5), asfloat(v12))); // 000f50
    }
    live = live || j_00f54; // 000f54
    if (live) {
        ex = m12; // 000f54
        if (ex) v12 = v41; // 000f58
        if (ex) v44 = v35; // 000f5c
        if (ex) v34 = asuint(0.0f); // 000f60
    }
    live = live || j_00f64; // 000f64
    if (live) {
        ex = m26; // 000f64
        if (ex) v13 = asuint(0.0f); // 000f68
    }
    live = live || j_00f6c; // 000f6c
    if (live) {
        ex = m24 && !ex; scc = ex; // 000f6c
        j_0101c = j_0101c || (!ex); live = !(!ex); // 000f70
    }
    if (live) {
        if (ex) v13 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v40))); // 000f78
        vcc = ex && (asuint(0.0f)!=v15); // 000f80
        if (ex) v12 = (0x10u | v12); // 000f84
        if (ex) v39 = asuint(0.0f); // 000f88
        m0 = ex; // 000f8c
        if (ex) v14 = uint(asfloat(v13)); // 000f90
        if (ex) v13 = (vcc ? v35 : asuint(0.0f)); // 000f94
        if (ex) v14 = ((v14 & 0x80u) | v15); // 000f98
        ex = ex && (asuint(0.0f)!=v14); // 000fa4
        if (ex) v14 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v18))); // 000fa8
        if (ex) v14 = uint(asfloat(v14)); // 000fb0
        if (ex) v39 = bfe_u32(v14, 0x6u, 0x1u); // 000fb4
        ex = m0; // 000fbc
        if (ex) v44 = asuint(0.0f); // 000fc0
        { bool t = vcc; m0 = ex; ex = ex && t; scc = ex; } // 000fc4
        j_01010 = j_01010 || (!ex); live = !(!ex); // 000fc8
    }
    if (live) {
        if (ex) v14 = asuint(fsub(asfloat(v38), asfloat(v6))); // 000fcc
        if (ex) v18 = asuint(fsub(asfloat(v21), asfloat(v7))); // 000fd0
        if (ex) v20 = asuint(fsub(asfloat(v20), asfloat(v5))); // 000fd4
        if (ex) v44 = v35; // 000fd8
        if (ex) v14 = asuint(fmad(asfloat(v13), asfloat(v14), asfloat(v6))); // 000fdc
        if (ex) v18 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v7))); // 000fe4
        if (ex) v13 = asuint(fmad(asfloat(v13), asfloat(v20), asfloat(v5))); // 000fec
        if (ex) v21 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 000ff4
        if (ex) v21 = asuint(fmad(asfloat(v18), asfloat(v18), asfloat(v21))); // 000ff8
        if (ex) v21 = asuint(fmad(asfloat(v13), asfloat(v13), asfloat(v21))); // 000ffc
        if (ex) v20 = asuint(rsq_safe(asfloat(v21))); // 001000
        if (ex) v21 = asuint(mul_legacy(asfloat(v20), asfloat(v18))); // 001004
        if (ex) v38 = asuint(mul_legacy(asfloat(v20), asfloat(v14))); // 001008
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v13))); // 00100c
    }
    live = live || j_01010; // 001010
    if (live) {
        ex = m0; // 001010
        if (ex) v34 = asuint(0.0f); // 001014
        if (ex) v13 = v43; // 001018
    }
    live = live || j_0101c; // 00101c
    if (live) {
        ex = m24; // 00101c
        if (ex) v14 = ((v12 & 0x400u) | v15); // 001020
        m0 = ex && (asuint(0.0f)!=v39); // 00102c
        vcc = ex && (asuint(0.0f)!=v14); // 001034
        m0 = vcc && m0; scc = m0; // 001038
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 00103c
        j_01078 = j_01078 || (!ex); live = !(!ex); // 001040
    }
    if (live) {
        if (ex) v14 = asuint(fsub(asfloat(v38), asfloat(v6))); // 001044
        if (ex) v18 = asuint(fsub(asfloat(v21), asfloat(v7))); // 001048
        if (ex) v6 = asuint(fmad(asfloat(v44), asfloat(v14), asfloat(v6))); // 00104c
        if (ex) v14 = asuint(fsub(asfloat(v20), asfloat(v5))); // 001050
        if (ex) v7 = asuint(fmad(asfloat(v44), asfloat(v18), asfloat(v7))); // 001054
        if (ex) v18 = asuint(mul_legacy(asfloat(v6), asfloat(v6))); // 001058
        if (ex) v5 = asuint(fmad(asfloat(v44), asfloat(v14), asfloat(v5))); // 00105c
        if (ex) v18 = asuint(fmad(asfloat(v7), asfloat(v7), asfloat(v18))); // 001060
        if (ex) v18 = asuint(fmad(asfloat(v5), asfloat(v5), asfloat(v18))); // 001064
        if (ex) v20 = asuint(rsq_safe(asfloat(v18))); // 001068
        if (ex) v7 = asuint(mul_legacy(asfloat(v20), asfloat(v7))); // 00106c
        if (ex) v6 = asuint(mul_legacy(asfloat(v20), asfloat(v6))); // 001070
        if (ex) v5 = asuint(mul_legacy(asfloat(v20), asfloat(v5))); // 001074
    }
    live = live || j_01078; // 001078
    if (live) {
        ex = m28; // 001078
        if (ex) v35 = v13; // 00107c
    }
    live = live || j_01080; // 001080
    if (live) {
        ex = m10; // 001080
        if (ex) v13 = asuint(0.0f); // 001084
        if (ex) v21 = (0x7u & v11); // 001088
        if (ex) v18 = asuint(0.0f); // 00108c
        m66 = ex; // 001090
        if (ex) v14 = v13; // 001094
        if (ex) v15 = v13; // 001098
        if (ex) v20 = v13; // 00109c
        // ---- Unified 4-path routing (P1/P2/P3/P4 -> 1 body, wave_flags[path_id*4 + wave]) ----
        ex = ex && (7u != v21); // 0010a0
        j_0f78c = j_0f78c || (!ex); live = !(!ex); // 0010a4
    }
    if (live) {
        is_group_A = ((v12 & 0x490u) == 0u); // 0010b0-0010bc
        if (ex && is_group_A) { // 0010c4-001114: Group A NdotL+0.01>=0 early-out
            uint2 w_dir = raw_const_t(1u, 0x0u, 272u); uint3 d_sun = view_dword3(w_dir, 0u);
            float nd = fmad(asfloat(v7), fneg(asfloat(d_sun.x)), fneg(mul_legacy(asfloat(d_sun.y), asfloat(v6))));
            nd = fmad(fneg(asfloat(v5)), asfloat(d_sun.z), nd);
            if (!(0.0f <= fadd(asfloat(0x3c23d70au), nd))) ex = false;
        }
        j_0f78c = j_0f78c || (!ex); live = !(!ex);
    }
    if (live) {
        // Shared world-position reconstruction (001124-001194 === 008550-0085d8)
        if (ex) {
            float4 t4a0 = tex(list_word(0u, 0x4a0u)).Load(int3(uint2(v22, v23), 0));
            uint ov_bit = (v12 >> 6u) & 1u;
            bool use_ov = (asfloat(v37) == 0.0f) && (ov_bit == 1u);
            float d_ov = mul_legacy_strict(asfloat(s8), rcp_(fsub(asfloat(v36), t4a0.x)));
            v38 = use_ov ? asuint(d_ov) : v2;
            uint4 cam = view_dword4(cbv_at(e_1_120, 48u), 0u);
            v39 = asuint(fmad(asfloat(v38), asfloat(v27), asfloat(cam.x)));
            v40 = asuint(fmad(asfloat(v38), asfloat(v24), asfloat(cam.y)));
            v41 = asuint(fmad(asfloat(v38), asfloat(v25), asfloat(cam.z)));
        }
        bool needs_pppc_vol = ((v11 & 8u) != 0u); // 001140-001148 === 0085ac-0085b4
        path_id = (is_group_A ? 0u : 2u) | (needs_pppc_vol ? 1u : 0u);
        if (ex && needs_pppc_vol) { // 00482c-004dec === 00bbdc-00c190 PPPC convex volume test
            uint e_1_60 = list_word(1u, 0x60u); uint sh_1_60 = view_shift(e_1_60);
            bool vhit = test_pppc_all(e_1_60, sh_1_60, s98, s99, m90, float3(asfloat(v39), asfloat(v40), asfloat(v41)));
            if (!vhit) ex = false;
        }
        j_0f78c = j_0f78c || (!ex); live = !(!ex);
    }
    if (live) {
        if (ex) v20 = asuint(1.0f); // 0011ac
        { uint2 w = cbv_at(e_1_120, 280u); s24 = view_dword(w, 0u); } // 0011b4
        s0 = s24 >> (0x1u & 31u); scc = (s0 != 0u); // 0011c0
        s0 = 0x1u & s0; scc = (s0 != 0u); // 0011c4
        scc = (s0 == 0x1u); // 0011c8
        m0 = scc ? ex : false; // 0011cc
        vcc = ex && !m96; scc = vcc; // 0011d0
        spill_m0 = m0; // 0011d4
        j_01314 = j_01314 || (!vcc); live = !(!vcc); // 0011e4
    }
    if (live) {
        if (ex) v13 = asuint(0.0f); // 0011f8
        if (ex) v42 = asuint(1.0f); // 0011fc
        { uint2 w = raw_const(list_word(0u, 0x120u), view_shift(list_word(0u, 0x120u)), 580u); uint2 q = view_dword2(w, 0u); s0=q.x; s1=q.y; } // 001204
        { uint2 w = cbv_at(e_1_e0, 528u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u); s8=q0.x;s9=q0.y;s10=q0.z;s11=q0.w;s12=q1.x;s13=q1.y;s14=q1.z;s15=q1.w; } // 00120c
        { uint2 w = cbv_at(e_1_e0, 560u); uint4 q = view_dword4(w, 0u); s16=q.x; s17=q.y; s18=q.z; s19=q.w; } // 001214
        if (ex) v14 = asuint(mul_legacy(asfloat(s8), asfloat(v39))); // 001220
        if (ex) v15 = asuint(mul_legacy(asfloat(s12), asfloat(v39))); // 001224
        if (ex) v18 = asuint(mul_legacy(asfloat(s16), asfloat(v39))); // 001228
        if (ex) v14 = asuint(fmad(asfloat(s9), asfloat(v40), asfloat(v14))); // 00122c
        if (ex) v15 = asuint(fmad(asfloat(s13), asfloat(v40), asfloat(v15))); // 001230
        if (ex) v18 = asuint(fmad(asfloat(s17), asfloat(v40), asfloat(v18))); // 001234
        if (ex) v14 = asuint(fmad(asfloat(s10), asfloat(v41), asfloat(v14))); // 001238
        if (ex) v15 = asuint(fmad(asfloat(s14), asfloat(v41), asfloat(v15))); // 00123c
        if (ex) v18 = asuint(fmad(asfloat(s18), asfloat(v41), asfloat(v18))); // 001240
        if (ex) v20 = asuint(fadd(asfloat(s11), asfloat(v14))); // 001244
        if (ex) v36 = asuint(fadd(asfloat(s15), asfloat(v15))); // 001248
        if (ex) v18 = asuint(fadd(asfloat(s19), asfloat(v18))); // 00124c
        if (ex) v14 = asuint(fmad(asfloat(v20), 2.0f, -1.0f)); // 001250
        if (ex) v15 = asuint(fmad(asfloat(v36), 2.0f, -1.0f)); // 001258
        m2 = ex && (abs(asfloat(v14))<=1.0f); // 001260
        m8 = ex && (abs(asfloat(v15))<=1.0f); // 001268
        if (ex) v43 = (0x7fffffffu & v14); // 001270
        if (ex) v44 = (0x7fffffffu & v15); // 001278
        if (ex) v14 = v13; // 001280
        if (ex) v15 = v13; // 001284
        m2 = m2 && m8; scc = m2; // 001288
        { bool t = m2; m2 = ex; ex = ex && t; scc = ex; } // 00128c
        j_012e0 = j_012e0 || (!ex); live = !(!ex); // 001290
    }
    if (live) {
        if (ex) v13 = asuint(1.0f); // 00129c
        s16 = 0x92u; // 0012a0
        s17 = 0xc00000u; // 0012a4
        s18 = 0x14500000u; // 0012ac
        s19 = asuint(0.0f); // 0012b4
        if (ex) { float4 t = tex(list_word(0u, 0x4e0u)).SampleLevel(samp_1, float2(asfloat(v20), asfloat(v36)), asfloat(v13)); v13 = asuint(t.x); v14 = asuint(t.y); v15 = asuint(t.z); } // 0012bc
        if (ex) v20 = asuint(vmax(asfloat(v43), asfloat(v44))); // 0012c8
        if (ex) v20 = asuint(fadd(asfloat(0xbf666666u), asfloat(v20))); // 0012cc
        if (ex) v42 = asuint(saturate(mul_legacy(asfloat(0x41200000u), asfloat(v20)))); // 0012d4
    }
    live = live || j_012e0; // 0012e0
    if (live) {
        ex = m2; // 0012e0
        if (ex) v13 = asuint(fmad(asfloat(v14), asfloat(v18), fneg(asfloat(v13)))); // 0012e8
        if (ex) v13 = asuint(vmax(0.0f, asfloat(v13))); // 0012f0
        if (ex) v13 = asuint(vmin(asfloat(v15), asfloat(v13))); // 0012f4
        if (ex) v13 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v13))); // 0012f8
        if (ex) v13 = asuint(exp2_(asfloat(v13))); // 001300
        if (ex) v20 = asuint(saturate(fadd(asfloat(v13), asfloat(s1)))); // 001304
        if (ex) v13 = asuint(fsub(asfloat(s0), asfloat(v20))); // 00130c
        if (ex) v20 = asuint(fmad(asfloat(v13), asfloat(v42), asfloat(v20))); // 001310
    }
    live = live || j_01314; // 001314
    if (live) {
        if (ex) v47 = uint(int(asfloat(v28))); // 001324
        if (ex) v48 = uint(int(asfloat(v32))); // 001328
        if (ex) v14 = asuint(0.0f); // 00132c
        m2 = ex && (0.0f<asfloat(v35)); // 001338
        if (ex) v13 = (0x3fu & v47); // 001340
        if (ex) v15 = (0x3fu & v48); // 001344
        s63 = s24 & 0x2u; scc = (s63 != 0u); // 001348
        vcc = ex && (asuint(0.0f)==v21); // 00134c
        if (ex) v18 = asuint(mul_legacy(asfloat(v38), asfloat(v29))); // 001350
        if (ex) v44 = asuint(mul_legacy(asfloat(v38), asfloat(v31))); // 001354
        if (ex) v42 = asuint(mul_legacy(asfloat(v38), asfloat(v33))); // 001358
        { uint2 w = raw_const(e_0_140, sh_0_140, 1520u); s62 = view_dword(w, 0u); } // 001360
        if (ex) { float4 t = tex_array(list_word(0u, 0x5e0u)).Load(int4(uint3(v13, v15, v14), 0)); v13 = asuint(t.x); } // 001368
        spill_m4 = m2; // 001374
        s0 = s62 & 0x3fu; scc = (s0 != 0u); // 001388
        if (ex) v15 = asuint(float(s0 & 0xffu)); // 00138c
        { uint2 w = cbv_at(e_1_e0, 136u); uint2 q = view_dword2(w, 0u); s76=q.x; s77=q.y; } // 001390
        { uint2 w = cbv_at(e_1_e0, 452u); s0 = view_dword(w, 0u); } // 001398
        scc = (s0 != asuint(0.0f)); // 0013a4
        m80 = scc ? ex : false; // 0013a8
        scc = (s76 != asuint(0.0f)); // 0013ac
        m78 = scc ? ex : false; // 0013b0
        m0 = vcc && m2; scc = m0; // 0013b4
        if (ex) v13 = asuint(fmad(asfloat(0x3f1e377au), asfloat(v15), asfloat(v13))); // 0013bc
        if (ex) v36 = asuint(fract_(asfloat(v13))); // 0013c4
        if (ex) v13 = asuint(trunc_(asfloat(v36))); // 0013c8
        if (ex) v13 = asuint(fsub(asfloat(v36), asfloat(v13))); // 0013cc
        if (ex) v45 = asuint(sin_turns(asfloat(v13))); // 0013d0
        if (ex) v46 = asuint(cos_turns(asfloat(v13))); // 0013d4
        if (ex) v13 = v14; // 0013d8
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 0013dc
        j_01434 = j_01434 || (!ex); live = !(!ex); // 0013e0
    }
    if (live) {
        if (ex) { uint2 w = raw_at(list_word(0u, 0x260u), view_shift(list_word(0u, 0x260u)), (v30 * 48u + 12u)); v13 = view_dword(w, 0u); } // 0013f8
        if (ex) v13 = (v13 >> (0x10u & 31u)); // 001404
        if (ex) { uint2 w = raw_at(list_word(0u, 0x60u), view_shift(list_word(0u, 0x60u)), (v13 * 32u + 24u)); v13 = view_dword(w, 0u); } // 001408
        if (ex) v14 = (0x300000u & v13); // 001414
        if (ex) v13 = bfe_u32(v13, 0x14u, 0x1u); // 00141c
        vcc = ex && (0x200000u==v14); // 001424
        if (ex) v14 = (vcc ? 0x1u : asuint(0.0f)); // 00142c
    }
    live = live || j_01434; // 001434
    if (live) {
        ex = m0; // 001434
        if (ex) v43 = asuint(0.0f); // 001440
        { uint2 w = cbv_at(e_1_e0, 60u); s0 = view_dword(w, 0u); } // 001448
        m8 = ex && (asuint(0.0f)!=v13); // 001454
        if (ex) v13 = asuint(1.0f); // 00145c
        scc = (s0 != asuint(0.0f)); // 001464
        j_02740 = j_02740 || (!scc); live = !(!scc); // 001468
    }
    if (live) {
        if (ex) v13 = asuint(mul_legacy(asfloat(v6), asfloat(v24))); // 001474
        m2 = m54; // 001478
        vcc = ex && (0x6u!=v26); // 00147c
        m82 = m86; // 001480
        m60 = m84; // 001484
        if (ex) v15 = asuint(fmad(asfloat(v7), fneg(asfloat(v27)), fneg(asfloat(v13)))); // 001488
        m86 = m50; // 001490
        m84 = m48; // 001494
        if (ex) v15 = asuint(fmad(fneg(asfloat(v5)), asfloat(v25), asfloat(v15))); // 001498
        if (ex) v13 = asuint(mul_legacy(asfloat(v15), asfloat(v34))); // 0014a0
        if (ex) v15 = asuint(mul_legacy(asfloat(s95), -0.5f)); // 0014a4
        { uint2 w = cbv_at(e_1_e0, 80u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u); s16=q0.x;s17=q0.y;s18=q0.z;s19=q0.w;s20=q1.x;s21=q1.y;s22=q1.z;s23=q1.w; } // 0014b0
        { uint2 w = cbv_at(e_1_e0, 336u); uint4 q = view_dword4(w, 0u); s52=q.x; s53=q.y; s54=q.z; s55=q.w; } // 0014b8
        m16 = ex && (asuint(0.0f)!=v14); // 0014c4
        if (ex) v14 = asuint(mul_legacy(asfloat(s95), 0.5f)); // 0014cc
        if (ex) v13 = asuint(med3_f32(asfloat(v13), asfloat(v15), asfloat(v14))); // 0014d4
        if (ex) v14 = asuint(fmul(vmin(abs(asfloat(v34)), asfloat(v14)), 0.5f)); // 0014dc
        if (ex) v43 = (vcc ? v14 : asuint(0.0f)); // 0014e4
        vcc = ex && m80; scc = vcc; // 0014e8
        if (ex) v43 = asuint(fmad(asfloat(0x3fc00000u), abs(asfloat(v13)), asfloat(v43))); // 0014ec
        if (ex) v49 = s20; // 0014f8
        if (ex) v13 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(s55))); // 0014fc
        s53 = v13; // 001508 (uniform readfirstlane)
        if (ex) v13 = asuint(fmad(fneg(asfloat(s71)), asfloat(v36), 0.5f)); // 00150c
        if (ex) v14 = asuint(fmad(asfloat(s20), fneg(asfloat(s54)), asfloat(v13))); // 001514
        if (ex) v15 = asuint(fmad(asfloat(s21), fneg(asfloat(s54)), asfloat(v13))); // 00151c
        if (ex) v51 = asuint(fmad(asfloat(s22), fneg(asfloat(s54)), asfloat(v13))); // 001524
        { uint2 w = cbv_at(e_1_e0, 144u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u), q2=_b.Load4(_o+32u), q3=_b.Load4(_o+48u); s20=q0.x;s21=q0.y;s22=q0.z;s23=q0.w;s24=q1.x;s25=q1.y;s26=q1.z;s27=q1.w;s28=q2.x;s29=q2.y;s30=q2.z;s31=q2.w;s32=q3.x;s33=q3.y;s34=q3.z;s35=q3.w; } // 00152c
        { uint2 w = cbv_at(e_1_e0, 208u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u), q2=_b.Load4(_o+32u), q3=_b.Load4(_o+48u); s36=q0.x;s37=q0.y;s38=q0.z;s39=q0.w;s40=q1.x;s41=q1.y;s42=q1.z;s43=q1.w;s44=q2.x;s45=q2.y;s46=q2.z;s47=q2.w;s48=q3.x;s49=q3.y;s50=q3.z;s51=q3.w; } // 001534
        if (ex) v50 = asuint(fmad(asfloat(s20), asfloat(v18), asfloat(s36))); // 001540
        if (ex) v52 = asuint(fmad(asfloat(s21), asfloat(v44), asfloat(s37))); // 001548
        if (ex) v53 = asuint(fmad(asfloat(s22), asfloat(v42), asfloat(s38))); // 001550
        if (ex) v13 = asuint(vmax(abs(asfloat(v50)), abs(asfloat(v52)))); // 001558
        j_01584 = j_01584 || (!vcc); live = !(!vcc); // 001560
    }
    if (live) {
        if (ex) v54 = asuint(fadd(-0.5f, asfloat(v53))); // 001564
        if (ex) v54 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v54)))); // 001568
        if (ex) v54 = asuint(vmax(0.0f, asfloat(v54))); // 001574
        if (ex) v54 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v54))); // 001578
        if (ex) v13 = asuint(vmax(asfloat(v54), asfloat(v13))); // 001580
    }
    live = live || j_01584; // 001584
    if (live) {
        if (ex) v60 = 0x8u; // 001584
        m0 = ex; // 001588
        ex = ex && (asfloat(v13)<asfloat(v14)); // 00158c
        j_01608 = j_01608 || (!ex); live = !(!ex); // 001590
    }
    if (live) {
        if (ex) v14 = 0xffffffffu; // 00159c
        { uint2 w = raw_const(e_0_140, sh_0_140, 1324u); s10 = view_dword(w, 0u); } // 0015a4
        scc = (s10 != asuint(1.0f)); // 0015b0
        j_015fc = j_015fc || (!scc); live = !(!scc); // 0015b4
    }
    if (live) {
        if (ex) v14 = uint(asfloat(s64)); // 0015b8
        if (ex) v14 = (v14 * v48); // 0015c4
        if (ex) v14 = (v14 + v47); // 0015cc
        if (ex) v54 = (v14 >> (0x5u & 31u)); // 0015d0
        if (ex) v14 = (0x1u << (v14 & 31u)); // 0015d4
        if (ex) { uint2 w = raw_at(list_word(0u, 0x220u), view_shift(list_word(0u, 0x220u)), (v54 * 4u)); v54 = view_dword(w, 0u); } // 0015e0
        if (ex) v14 = (v14 & v54); // 0015ec
        vcc = ex && (asuint(0.0f)!=v14); // 0015f0
        if (ex) v14 = (vcc ? asuint(fneg(asfloat(0x00000001u))) : asuint(0.0f)); // 0015f4
    }
    live = live || j_015fc; // 0015fc
    if (live) {
        vcc = ex && (0xffffffffu==v14); // 0015fc
        if (ex) v60 = (vcc ? 0x9u : 0x8u); // 001600
    }
    live = live || j_01608; // 001608
    if (live) {
        ex = m0; // 001608
        if (ex) v54 = asuint(fmad(asfloat(s24), asfloat(v18), asfloat(s40))); // 00160c
        if (ex) v55 = asuint(fmad(asfloat(s25), asfloat(v44), asfloat(s41))); // 001614
        if (ex) v56 = asuint(fmad(asfloat(s26), asfloat(v42), asfloat(s42))); // 00161c
        vcc = ex && m80; scc = vcc; // 001624
        if (ex) v14 = asuint(vmax(abs(asfloat(v54)), abs(asfloat(v55)))); // 001628
        j_01654 = j_01654 || (!vcc); live = !(!vcc); // 001630
    }
    if (live) {
        if (ex) v57 = asuint(fadd(-0.5f, asfloat(v56))); // 001634
        if (ex) v57 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v57)))); // 001638
        if (ex) v57 = asuint(vmax(0.0f, asfloat(v57))); // 001644
        if (ex) v57 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v57))); // 001648
        if (ex) v14 = asuint(vmax(asfloat(v57), asfloat(v14))); // 001650
    }
    live = live || j_01654; // 001654
    if (live) {
        if (ex) v61 = (0x2u | v60); // 001654
        vcc = ex && (asfloat(v14)<asfloat(v15)); // 001658
        if (ex) v57 = asuint(fmad(asfloat(s28), asfloat(v18), asfloat(s44))); // 00165c
        if (ex) v58 = asuint(fmad(asfloat(s29), asfloat(v44), asfloat(s45))); // 001664
        if (ex) v59 = asuint(fmad(asfloat(s30), asfloat(v42), asfloat(s46))); // 00166c
        if (ex) v60 = (vcc ? v61 : v60); // 001674
        vcc = ex && m80; scc = vcc; // 001678
        if (ex) v15 = asuint(vmax(abs(asfloat(v57)), abs(asfloat(v58)))); // 00167c
        j_016a8 = j_016a8 || (!vcc); live = !(!vcc); // 001684
    }
    if (live) {
        if (ex) v61 = asuint(fadd(-0.5f, asfloat(v59))); // 001688
        if (ex) v61 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v61)))); // 00168c
        if (ex) v61 = asuint(vmax(0.0f, asfloat(v61))); // 001698
        if (ex) v61 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v61))); // 00169c
        if (ex) v15 = asuint(vmax(asfloat(v61), asfloat(v15))); // 0016a4
    }
    live = live || j_016a8; // 0016a8
    if (live) {
        if (ex) v61 = s50; // 0016a8
        if (ex) v44 = asuint(fmad(asfloat(s33), asfloat(v44), asfloat(s49))); // 0016ac
        if (ex) v62 = asuint(fmad(asfloat(s32), asfloat(v18), asfloat(s48))); // 0016b4
        if (ex) v63 = (0x4u | v60); // 0016bc
        vcc = ex && (asfloat(v15)<asfloat(v51)); // 0016c0
        if (ex) v61 = asuint(fmad(asfloat(s34), asfloat(v42), asfloat(v61))); // 0016c4
        if (ex) v18 = asuint(vmax(abs(asfloat(v62)), abs(asfloat(v44)))); // 0016c8
        if (ex) v51 = (vcc ? v63 : v60); // 0016d0
        vcc = ex && m80; scc = vcc; // 0016d4
        j_016fc = j_016fc || (!vcc); live = !(!vcc); // 0016d8
    }
    if (live) {
        if (ex) v42 = asuint(fadd(-0.5f, asfloat(v61))); // 0016dc
        if (ex) v42 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v42)))); // 0016e0
        if (ex) v42 = asuint(vmax(0.0f, asfloat(v42))); // 0016ec
        if (ex) v42 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v42))); // 0016f0
        if (ex) v18 = asuint(vmax(asfloat(v42), asfloat(v18))); // 0016f8
    }
    live = live || j_016fc; // 0016fc
    if (live) {
        if (ex) v42 = firstbitlow(v51); // 00170c
        if (ex) v51 = asuint(fadd(asfloat(0xc20c0000u), asfloat(v38))); // 001710
        if (ex) v65 = asuint(rcp_(asfloat(s52))); // 001720
        if (ex) v60 = (0x9u + v42); // 001724
        if (ex) v64 = asuint(saturate(mul_legacy(asfloat(0xbd4ccccdu), asfloat(v51)))); // 001728
        m12 = ex && (0x1u==v42); // 001734
        if (ex) v63 = asuint(float(int(v42))); // 00173c
        m14 = ex && (0x2u==v42); // 001740
        m18 = ex && (asuint(0.0f)==v42); // 001748
        vcc = ex && (0x3u==v42); // 001750
        if (ex) v42 = (m12 ? v54 : v50); // 001754
        if (ex) v50 = (m12 ? v55 : v52); // 00175c
        if (ex) v52 = (m12 ? v56 : v53); // 001764
        if (ex) v53 = asuint(fadd(asfloat(v63), asfloat(v63))); // 00176c
        if (ex) v54 = asuint(fadd(0.5f, asfloat(v63))); // 001770
        if (ex) v42 = (m14 ? v57 : v42); // 001774
        { uint2 w = raw_const(list_word(1u, 0x0u), view_shift(list_word(1u, 0x0u)), 272u); uint4 q = view_dword4(w, 0u); s32=q.x; s33=q.y; s34=q.z; s35=q.w; } // 001780
        if (ex) { uint2 w = cbv_at_index(e_1_e0, (v60 * 16u + 8u)); v51 = view_dword(w, 0u); } // 001788
        { uint2 w = cbv_at(e_1_e0, 272u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u); s20=q0.x;s21=q0.y;s22=q0.z;s23=q0.w;s24=q1.x;s25=q1.y;s26=q1.z;s27=q1.w; } // 001790
        if (ex) v50 = (m14 ? v58 : v50); // 001798
        { uint2 w = cbv_at(e_1_120, 292u); s0 = view_dword(w, 0u); } // 0017a0
        { uint2 w = cbv_at(e_1_e0, 304u); uint4 q = view_dword4(w, 0u); s28=q.x; s29=q.y; s30=q.z; s31=q.w; } // 0017a8
        if (ex) v55 = (m14 ? v59 : v52); // 0017b0
        if (ex) v53 = asuint(fmad(asfloat(v53), asfloat(v64), 1.0f)); // 0017b8
        if (ex) v56 = (vcc ? v44 : v50); // 0017c0
        if (ex) v42 = (vcc ? v62 : v42); // 0017c4
        if (ex) v60 = v36; // 0017c8
        if (ex) v44 = (vcc ? v61 : v55); // 0017cc
        if (ex) v53 = asuint(rcp_(asfloat(v53))); // 0017d0
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v56))); // 0017d4
        if (ex) v42 = asuint(fadd(0.5f, asfloat(v42))); // 0017d8
        if (ex) v52 = asuint(mul_legacy(asfloat(s33), asfloat(v6))); // 0017e0
        if (ex) v50 = s25; // 0017e4
        if (ex) v57 = s21; // 0017e8
        if (ex) v56 = asuint(mul_legacy_strict(asfloat(v53), asfloat(v43))); // 0017ec
        if (ex) v52 = asuint(fmad(asfloat(s32), asfloat(v7), asfloat(v52))); // 0017f0
        if (ex) v55 = s29; // 0017f4
        if (ex) v50 = (m12 ? v50 : s24); // 0017f8
        if (ex) v57 = (m12 ? v57 : s20); // 001800
        scc = (s0 != asuint(0.0f)); // 001808
        if (ex) v52 = asuint(fmad(asfloat(s34), asfloat(v5), asfloat(v52))); // 00180c
        if (ex) v55 = (m12 ? v55 : s28); // 001810
        if (ex) v50 = (m14 ? s26 : v50); // 001818
        if (ex) v57 = (m14 ? s22 : v57); // 001820
        if (ex) v43 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v54))); // 001828
        if (ex) v58 = asuint(saturate(fadd(asfloat(v52), 1.0f))); // 001830
        if (ex) v55 = (m14 ? s30 : v55); // 001838
        if (ex) v59 = (vcc ? s27 : v50); // 001840
        if (ex) v50 = (vcc ? s23 : v57); // 001848
        m10 = ex && (0.0f<asfloat(v52)); // 001850
        if (ex) v57 = asuint(mul_legacy_strict(asfloat(v58), asfloat(v65))); // 001858
        if (ex) v53 = (vcc ? s31 : v55); // 00185c
        m40 = scc ? ex : false; // 001864
        if (ex) v54 = v50; // 001868
        m0 = m16 && m10; scc = m0; // 00186c
        if (ex) v55 = asuint(fmad(asfloat(v57), asfloat(v59), asfloat(v50))); // 001870
        m0 = m18 && m0; scc = m0; // 001878
        if (ex) v53 = asuint(vmin(asfloat(v55), asfloat(v53))); // 00187c
        if (ex) v44 = asuint(fmad(fneg(asfloat(v56)), asfloat(v51), asfloat(v44))); // 001884
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 00188c
        if (ex) v52 = asuint(fsub(1.0f, abs(asfloat(v52)))); // 001890
        if (ex) v52 = asuint(fmad(asfloat(0x40e00000u), asfloat(v52), 2.0f)); // 001898
        if (ex) v60 = asuint(fadd(asfloat(v52), asfloat(v36))); // 0018a4
        if (ex) v54 = asuint(mul_legacy(asfloat(v52), asfloat(v50))); // 0018a8
        ex = m0; // 0018ac
        if (ex) v44 = asuint(fsub(asfloat(v44), asfloat(v54))); // 0018c0
        if (ex) v52 = asuint(fsub(1.0f, asfloat(v20))); // 0018c4
        if (ex) v44 = asuint(fmad(fneg(asfloat(v53)), asfloat(v60), asfloat(v44))); // 0018c8
        if (ex) v52 = asuint(saturate(mul_legacy(asfloat(0x3faaaaabu), asfloat(v52)))); // 0018d0
        { uint2 w = cbv_at(list_word(1u, 0x100u), 192u); uint4 q = view_dword4(w, 0u); s20=q.x; s21=q.y; s22=q.z; s23=q.w; } // 0018e0
        { uint2 w = cbv_at(list_word(0u, 0x860u), 1852u); s44 = view_dword(w, 0u); } // 0018e8
        { uint2 w = cbv_at(list_word(0u, 0x860u), 1856u); uint4 q = view_dword4(w, 0u); s28=q.x; s29=q.y; s30=q.z; s31=q.w; } // 0018f0
        if (ex) v41 = asuint(fsub(asfloat(v41), asfloat(s22))); // 0018fc
        s0 = s44 & 0x3u; scc = (s0 != 0u); // 001900
        scc = (s0 != asuint(0.0f)); // 001904
        m16 = ex && (asfloat(s31)>asfloat(v41)); // 001908
        m24 = scc ? ex : false; // 001910
        m0 = m16 && m24; scc = m0; // 001914
        { bool t = m0; m42 = ex; ex = ex && t; scc = ex; } // 001918
        j_01bfc = j_01bfc || (!ex); live = !(!ex); // 00191c
    }
    if (live) {
        if (ex) v53 = s30; // 001928
        if (ex) v55 = s29; // 00192c
        if (ex) v57 = s28; // 001930
        s0 = s44 & 0x8u; scc = (s0 != 0u); // 001934
        scc = (s0 != asuint(0.0f)); // 001938
        { uint2 w = cbv_at(list_word(0u, 0x860u), 1840u); uint4 q = view_dword4(w, 0u); s32=q.x; s33=q.y; s34=q.z; s35=q.w; } // 001940
        if (ex) v54 = s34; // 00194c
        if (ex) v56 = s33; // 001950
        if (ex) v58 = s32; // 001954
        j_01b20 = j_01b20 || (!scc); live = !(!scc); // 001958
    }
    if (live) {
        if (ex) v39 = asuint(fsub(asfloat(v39), asfloat(s20))); // 00195c
        if (ex) v40 = asuint(fsub(asfloat(v40), asfloat(s21))); // 001960
        s36 = 0x92u; // 00196c
        s37 = 0xc00000u; // 001970
        s38 = 0x14500000u; // 001978
        s39 = asuint(0.0f); // 001980
        { uint2 w = cbv_at(list_word(0u, 0x8a0u), 0u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u); s16=q0.x;s17=q0.y;s18=q0.z;s19=q0.w;s20=q1.x;s21=q1.y;s22=q1.z;s23=q1.w; } // 001988
        if (ex) v55 = asuint(mul_legacy(asfloat(s22), 0.5f)); // 001994
        if (ex) v56 = asuint(mul_legacy(asfloat(s23), 0.5f)); // 00199c
        if (ex) v57 = asuint(fmad(-0.5f, asfloat(s22), asfloat(v39))); // 0019a4
        if (ex) v58 = asuint(fmad(-0.5f, asfloat(s23), asfloat(v40))); // 0019ac
        if (ex) v53 = asuint(rcp_(asfloat(s22))); // 0019b4
        if (ex) v57 = asuint(fsub(asfloat(v57), asfloat(s20))); // 0019b8
        if (ex) v58 = asuint(fsub(asfloat(v58), asfloat(s21))); // 0019bc
        if (ex) v55 = asuint(rcp_(asfloat(v55))); // 0019c0
        if (ex) v56 = asuint(rcp_(asfloat(v56))); // 0019c4
        if (ex) v55 = asuint(saturate(mul_legacy_strict(abs(asfloat(v57)), asfloat(v55)))); // 0019c8
        if (ex) v54 = asuint(rcp_(asfloat(s23))); // 0019d0
        if (ex) v56 = asuint(saturate(mul_legacy_strict(abs(asfloat(v58)), asfloat(v56)))); // 0019d4
        if (ex) v57 = asuint(rcp_(asfloat(s18))); // 0019dc
        if (ex) v61 = asuint(vmax(asfloat(v55), asfloat(v56))); // 0019e0
        if (ex) v55 = asuint(fsub(asfloat(v39), asfloat(s20))); // 0019e4
        if (ex) v56 = asuint(fsub(asfloat(v40), asfloat(s21))); // 0019e8
        if (ex) v39 = asuint(fsub(asfloat(v39), asfloat(s16))); // 0019f4
        if (ex) v58 = asuint(rcp_(asfloat(s19))); // 0019f8
        if (ex) v62 = asuint(mul_legacy_strict(asfloat(v55), asfloat(v53))); // 0019fc
        if (ex) v63 = asuint(fmad(fneg(asfloat(v56)), asfloat(v54), 1.0f)); // 001a00
        if (ex) v40 = asuint(fsub(asfloat(v40), asfloat(s17))); // 001a08
        if (ex) v39 = asuint(mul_legacy_strict(asfloat(v39), asfloat(v57))); // 001a0c
        if (ex) v61 = asuint(fadd(asfloat(0xbf4ccccdu), asfloat(v61))); // 001a10
        if (ex) v40 = asuint(fmad(fneg(asfloat(v40)), asfloat(v58), 1.0f)); // 001a18
        if (ex) v61 = asuint(saturate(mul_legacy(asfloat(0x40a00001u), asfloat(v61)))); // 001a20
        if (ex) v64 = asuint(fadd(fmul(-2.0f, asfloat(v61)), asfloat(0x40400000u))); // 001a2c
        if (ex) v61 = asuint(mul_legacy(asfloat(v61), asfloat(v61))); // 001a34
        if (ex) { float4 t = tex(list_word(0u, 0x4c0u)).SampleLevel(samp_1, float2(asfloat(v62), asfloat(v63)), 0.0f); v53 = asuint(t.x); v54 = asuint(t.y); v55 = asuint(t.z); v56 = asuint(t.w); } // 001a3c
        if (ex) v61 = asuint(mul_legacy(asfloat(v61), asfloat(v64))); // 001a54
        if (ex) { float4 t = tex(list_word(0u, 0x380u)).SampleLevel(samp_1, float2(asfloat(v39), asfloat(v40)), 0.0f); v57 = asuint(t.x); v58 = asuint(t.y); v59 = asuint(t.z); v60 = asuint(t.w); } // 001a5c
        if (ex) v57 = asuint(fsub(asfloat(v57), asfloat(v53))); // 001a78
        if (ex) v58 = asuint(fsub(asfloat(v58), asfloat(v54))); // 001a7c
        if (ex) v59 = asuint(fsub(asfloat(v59), asfloat(v55))); // 001a80
        if (ex) v60 = asuint(fsub(asfloat(v60), asfloat(v56))); // 001a84
        if (ex) v64 = asuint(fmad(asfloat(v61), asfloat(v57), asfloat(v53))); // 001a88
        if (ex) v65 = asuint(fmad(asfloat(v61), asfloat(v58), asfloat(v54))); // 001a90
        if (ex) v66 = asuint(fmad(asfloat(v61), asfloat(v59), asfloat(v55))); // 001a98
        if (ex) v67 = asuint(fmad(asfloat(v61), asfloat(v60), asfloat(v56))); // 001aa0
        if (ex) { float4 t = tex(list_word(0u, 0x720u)).SampleLevel(samp_1, float2(asfloat(v62), asfloat(v63)), 0.0f); v53 = asuint(t.x); v54 = asuint(t.y); v55 = asuint(t.z); v56 = asuint(t.w); } // 001aac
        if (ex) { float4 t = tex(list_word(0u, 0x340u)).SampleLevel(samp_1, float2(asfloat(v39), asfloat(v40)), 0.0f); v57 = asuint(t.x); v58 = asuint(t.y); v59 = asuint(t.z); v60 = asuint(t.w); } // 001ac8
        if (ex) v39 = asuint(fsub(asfloat(v57), asfloat(v53))); // 001ad8
        if (ex) v40 = asuint(fsub(asfloat(v58), asfloat(v54))); // 001adc
        if (ex) v57 = asuint(fsub(asfloat(v59), asfloat(v55))); // 001ae0
        if (ex) v58 = asuint(fsub(asfloat(v60), asfloat(v56))); // 001ae4
        if (ex) v39 = asuint(fmad(asfloat(v61), asfloat(v39), asfloat(v53))); // 001ae8
        if (ex) v40 = asuint(fmad(asfloat(v61), asfloat(v40), asfloat(v54))); // 001af0
        if (ex) v53 = asuint(fmad(asfloat(v61), asfloat(v57), asfloat(v55))); // 001af8
        if (ex) v59 = asuint(fmad(asfloat(v61), asfloat(v58), asfloat(v56))); // 001b00
        if (ex) v58 = asuint(mul_legacy(asfloat(v64), asfloat(v67))); // 001b08
        if (ex) v56 = asuint(mul_legacy(asfloat(v65), asfloat(v67))); // 001b0c
        if (ex) v54 = asuint(mul_legacy(asfloat(v66), asfloat(v67))); // 001b10
        if (ex) v57 = asuint(mul_legacy(asfloat(v39), asfloat(v59))); // 001b14
        if (ex) v55 = asuint(mul_legacy(asfloat(v40), asfloat(v59))); // 001b18
        if (ex) v53 = asuint(mul_legacy(asfloat(v53), asfloat(v59))); // 001b1c
    }
    live = live || j_01b20; // 001b20
    if (live) {
        s0 = s44 & 0x28u; scc = (s0 != 0u); // 001b20
        scc = (s0 == 0x28u); // 001b24
        j_01b44 = j_01b44 || (!scc); live = !(!scc); // 001b28
    }
    if (live) {
        if (ex) v58 = asuint(mul_legacy(asfloat(s32), asfloat(v58))); // 001b2c
        if (ex) v56 = asuint(mul_legacy(asfloat(s33), asfloat(v56))); // 001b30
        if (ex) v54 = asuint(mul_legacy(asfloat(s34), asfloat(v54))); // 001b34
        if (ex) v57 = asuint(mul_legacy(asfloat(s28), asfloat(v57))); // 001b38
        if (ex) v55 = asuint(mul_legacy(asfloat(s29), asfloat(v55))); // 001b3c
        if (ex) v53 = asuint(mul_legacy(asfloat(s30), asfloat(v53))); // 001b40
    }
    live = live || j_01b44; // 001b44
    if (live) {
        s0 = s44 & 0x10u; scc = (s0 != 0u); // 001b44
        scc = (s0 != asuint(0.0f)); // 001b48
        j_01b98 = j_01b98 || (!scc); live = !(!scc); // 001b4c
    }
    if (live) {
        { uint2 w = cbv_at(list_word(0u, 0x860u), 1792u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u); s16=q0.x;s17=q0.y;s18=q0.z;s19=q0.w;s20=q1.x;s21=q1.y;s22=q1.z;s23=q1.w; } // 001b5c
        if (ex) v39 = asuint(fsub(asfloat(s16), asfloat(v58))); // 001b68
        if (ex) v40 = asuint(fsub(asfloat(s17), asfloat(v56))); // 001b6c
        if (ex) v59 = asuint(fsub(asfloat(s18), asfloat(v54))); // 001b70
        if (ex) v60 = asuint(fsub(asfloat(s20), asfloat(v57))); // 001b74
        if (ex) v61 = asuint(fsub(asfloat(s21), asfloat(v55))); // 001b78
        if (ex) v62 = asuint(fsub(asfloat(s22), asfloat(v53))); // 001b7c
        if (ex) v58 = asuint(fmad(asfloat(s19), asfloat(v39), asfloat(v58))); // 001b80
        if (ex) v56 = asuint(fmad(asfloat(s19), asfloat(v40), asfloat(v56))); // 001b84
        if (ex) v54 = asuint(fmad(asfloat(s19), asfloat(v59), asfloat(v54))); // 001b88
        if (ex) v57 = asuint(fmad(asfloat(s19), asfloat(v60), asfloat(v57))); // 001b8c
        if (ex) v55 = asuint(fmad(asfloat(s19), asfloat(v61), asfloat(v55))); // 001b90
        if (ex) v53 = asuint(fmad(asfloat(s19), asfloat(v62), asfloat(v53))); // 001b94
    }
    live = live || j_01b98; // 001b98
    if (live) {
        if (ex) v39 = asuint(vmax(asfloat(0x38d1b717u), fneg(asfloat(s70)))); // 001ba0
        if (ex) v40 = asuint(vmax(asfloat(v57), asfloat(v58))); // 001bac
        if (ex) v55 = asuint(vmax(asfloat(v55), asfloat(v56))); // 001bb0
        if (ex) v53 = asuint(vmax(asfloat(v53), asfloat(v54))); // 001bb4
        if (ex) v41 = asuint(fsub(asfloat(s31), asfloat(v41))); // 001bb8
        if (ex) v39 = asuint(rcp_(asfloat(v39))); // 001bbc
        if (ex) v40 = asuint(fadd(asfloat(v55), asfloat(v40))); // 001bc0
        if (ex) v40 = asuint(fadd(asfloat(v40), asfloat(v53))); // 001bc4
        if (ex) v39 = asuint(mul_legacy_strict(asfloat(v41), asfloat(v39))); // 001bc8
        if (ex) v40 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v40))); // 001bcc
        { uint2 w = cbv_at(e_1_e0, 76u); s0 = view_dword(w, 0u); } // 001bd8
        if (ex) v39 = asuint(vmax(0.0f, asfloat(v39))); // 001be0
        if (ex) v39 = asuint(mul_legacy(asfloat(v40), asfloat(v39))); // 001be4
        if (ex) v39 = asuint(mul_legacy(asfloat(s0), asfloat(v39))); // 001bec
        if (ex) v39 = asuint(exp2_(asfloat(v39))); // 001bf0
        if (ex) v39 = asuint(fsub(1.0f, asfloat(v39))); // 001bf4
        if (ex) v52 = asuint(vmax(asfloat(v52), asfloat(v39))); // 001bf8
    }
    live = live || j_01bfc; // 001bfc
    if (live) {
        ex = m42; // 001bfc
        { uint2 w = cbv_at(e_1_e0, 80u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u); s16=q0.x;s17=q0.y;s18=q0.z;s19=q0.w;s20=q1.x;s21=q1.y;s22=q1.z;s23=q1.w; } // 001c08
        if (ex) v40 = asuint(saturate(vmax(asfloat(v52), asfloat(v52)))); // 001c10
        if (ex) v39 = asuint(1.0f); // 001c18
        { uint2 w = cbv_at(e_1_e0, 112u); uint4 q = view_dword4(w, 0u); s24=q.x; s25=q.y; s26=q.z; s27=q.w; } // 001c20
        if (ex) v41 = (m12 ? s21 : v49); // 001c28
        if (ex) v40 = asuint(fmad(asfloat(s17), asfloat(v40), asfloat(s16))); // 001c30
        if (ex) v41 = (m14 ? s22 : v41); // 001c38
        if (ex) v52 = (vcc ? s23 : v41); // 001c40
        if (ex) v41 = s24; // 001c4c
        if (ex) v41 = (m12 ? s25 : v41); // 001c50
        if (ex) v41 = (m14 ? s26 : v41); // 001c58
        if (ex) v41 = (vcc ? s27 : v41); // 001c60
        if (ex) v49 = asuint(mul_legacy(asfloat(v40), asfloat(v41))); // 001c68
        { bool t = m2; m0 = ex; ex = ex && t; scc = ex; } // 001c6c
        j_01c8c = j_01c8c || (!ex); live = !(!ex); // 001c70
    }
    if (live) {
        if (ex) { float4 t = tex(list_word(0u, 0x760u)).Load(int3(uint2(v47, v48), 0)); v39 = asuint(t.x); } // 001c80
    }
    live = live || j_01c8c; // 001c8c
    if (live) {
        ex = m0; // 001c8c
        if (ex) v40 = asuint(0.0f); // 001c90
        m0 = ex; // 001c94
        ex = ex && (0.0f<asfloat(v39)); // 001c9c
        j_01cc8 = j_01cc8 || (!ex); live = !(!ex); // 001ca0
    }
    if (live) {
        { uint2 w = cbv_at(e_1_e0, 80u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u); s12=q0.x;s13=q0.y;s14=q0.z;s15=q0.w;s16=q1.x;s17=q1.y;s18=q1.z;s19=q1.w; } // 001ca4
        if (ex) v40 = asuint(fadd(asfloat(s14), -1.0f)); // 001cb0
        if (ex) v40 = asuint(fmad(asfloat(v40), asfloat(v39), 1.0f)); // 001cb8
        if (ex) v52 = asuint(mul_legacy(asfloat(v40), asfloat(v52))); // 001cc0
        if (ex) v40 = v39; // 001cc4
    }
    live = live || j_01cc8; // 001cc8
    if (live) {
        ex = m0; // 001cc8
        s20 = 0x92u; // 001cd4
        s21 = 0xc00000u; // 001cd8
        s22 = reversebits(0x28u); // 001ce0
        s23 = asuint(0.0f); // 001ce4
        m48 = m84; // 001ce8
        m50 = m86; // 001cec
        m84 = m60; // 001cf0
        m86 = m82; // 001cf4
        if (ex) { float4 t = tex(list_word(0u, 0x420u)).SampleLevel(samp_2, float2(asfloat(v42), asfloat(v43)), 0.0f); v39 = asuint(t.x); } // 001cfc
        m12 = ex && (2.0f>asfloat(v52)); // 001d08
        m0 = vcc || m12; scc = m0; // 001d10
        vcc = ex && m40; scc = vcc; // 001d14
        if (ex) v53 = (m0 ? 0x1u : asuint(0.0f)); // 001d18
        j_01d9c = j_01d9c || (!vcc); live = !(!vcc); // 001d20
    }
    if (live) {
        if (ex) v41 = 0xffffffffu; // 001d24
        m0 = (m0 != true); scc = m0; // 001d28
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 001d2c
        j_01d8c = j_01d8c || (!ex); live = !(!ex); // 001d30
    }
    if (live) {
        s20 = 0x92u; // 001d3c
        s21 = 0xc00000u; // 001d40
        s22 = reversebits(0x28u); // 001d48
        s23 = asuint(0.0f); // 001d4c
        if (ex) { float4 t = tex(list_word(0u, 0x520u)).SampleLevel(samp_2, float2(asfloat(v42), asfloat(v43)), 0.0f); v47 = asuint(t.x); v48 = asuint(t.y); } // 001d54
        if (ex) v41 = asuint(fsub(asfloat(v44), asfloat(v47))); // 001d64
        if (ex) v47 = asuint(fmad(0.5f, asfloat(v51), asfloat(v48))); // 001d68
        if (ex) v41 = asuint(mul_legacy(asfloat(v41), asfloat(v49))); // 001d70
        vcc = ex && (asfloat(v44)>asfloat(v47)); // 001d74
        m12 = ex && (!(2.0f<asfloat(v41))); // 001d78
        m12 = m12 || vcc; scc = m12; // 001d80
        if (ex) v41 = (m12 ? asuint(fneg(asfloat(0x00000001u))) : asuint(0.0f)); // 001d84
    }
    live = live || j_01d8c; // 001d8c
    if (live) {
        ex = m0; // 001d8c
        vcc = ex && (0xffffffffu==v41); // 001d90
        if (ex) v53 = (vcc ? 0x1u : asuint(0.0f)); // 001d94
    }
    live = live || j_01d9c; // 001d9c
    if (live) {
        if (ex) v41 = asuint(fadd(asfloat(v45), asfloat(v45))); // 001da4
        if (ex) v47 = asuint(mul_legacy(0.5f, asfloat(v46))); // 001da8
        if (ex) v48 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v45))); // 001dac
        if (ex) v54 = asuint(mul_legacy(0.5f, asfloat(v45))); // 001db4
        if (ex) v55 = asuint(mul_legacy(asfloat(0xbe000000u), asfloat(v46))); // 001db8
        if (ex) v41 = asuint(fmad(asfloat(s54), asfloat(v41), asfloat(v42))); // 001dc0
        if (ex) v47 = asuint(fmad(asfloat(s55), asfloat(v47), asfloat(v43))); // 001dc8
        if (ex) v51 = asuint(fmad(asfloat(s54), fneg(asfloat(v46)), asfloat(v42))); // 001dd0
        if (ex) v48 = asuint(fmad(asfloat(s55), asfloat(v48), asfloat(v43))); // 001dd8
        s20 = 0x3092u; // 001de0
        s21 = 0xc00000u; // 001de4
        s22 = 0x18500000u; // 001dec
        s23 = asuint(0.0f); // 001df4
        if (ex) v54 = asuint(fmad(asfloat(s54), asfloat(v54), asfloat(v42))); // 001df8
        if (ex) v55 = asuint(fmad(asfloat(s55), asfloat(v55), asfloat(v43))); // 001e00
        m44 = ex; // 001e08
        if (ex) { float t = tex(list_word(0u, 0x360u)).SampleCmpLevelZero(samp_3, float2(asfloat(v41), asfloat(v47)), asfloat(v44)); v41 = asuint(t); } // 001e10
        if (ex) { float t = tex(list_word(0u, 0x360u)).SampleCmpLevelZero(samp_3, float2(asfloat(v51), asfloat(v48)), asfloat(v44)); v47 = asuint(t); } // 001e1c
        if (ex) { float t = tex(list_word(0u, 0x360u)).SampleCmpLevelZero(samp_3, float2(asfloat(v54), asfloat(v55)), asfloat(v44)); v48 = asuint(t); } // 001e28
        if (ex) v41 = asuint(fadd(asfloat(v41), asfloat(v47))); // 001e38
        if (ex) v47 = asuint(fadd(asfloat(v41), asfloat(v48))); // 001e40
        if (ex) v48 = asuint(0.0f); // 001e44
        if (ex) v41 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v47))); // 001e48
        ex = ex && (asuint(0.0f)==v53); // 001e50
        j_0265c = j_0265c || (!ex); live = !(!ex); // 001e54
    }
    if (live) {
        vcc = ex && (asfloat(0x38d1b717u)<=asfloat(v41)); // 001e58
        if (ex) v51 = asuint(0.0f); // 001e60
        m0 = (m10 != true); scc = m0; // 001e64
        m0 = m0 || vcc; scc = m0; // 001e68
        { bool t = m0; m46 = ex; ex = ex && t; scc = ex; } // 001e6c
        j_02650 = j_02650 || (!ex); live = !(!ex); // 001e70
    }
    if (live) {
        if (ex) v48 = asuint(fmul(fmad(asfloat(v40), 0.5f, 0.5f), 2.0f)); // 001e74
        if (ex) v45 = asuint(mul_legacy(asfloat(v52), asfloat(v45))); // 001e7c
        if (ex) v51 = asuint(rcp_(asfloat(v52))); // 001e80
        if (ex) v46 = asuint(mul_legacy(asfloat(v52), asfloat(v46))); // 001e84
        if (ex) v48 = asuint(mul_legacy(asfloat(v52), asfloat(v48))); // 001e90
        if (ex) v52 = asuint(mul_legacy(asfloat(s54), asfloat(v45))); // 001e94
        if (ex) v45 = asuint(mul_legacy(asfloat(s53), asfloat(v45))); // 001e98
        if (ex) v55 = v42; // 001e9c
        s40 = 0x92u; // 001ea0
        if (ex) v48 = asuint(mul_legacy(asfloat(v48), asfloat(v50))); // 001ea4
        if (ex) v50 = asuint(mul_legacy(asfloat(s54), asfloat(v46))); // 001ea8
        if (ex) v53 = asuint(mul_legacy(asfloat(0x3f7746eau), asfloat(v52))); // 001eac
        if (ex) v46 = asuint(mul_legacy(asfloat(s53), asfloat(v46))); // 001eb4
        s41 = 0xc00000u; // 001eb8
        s42 = reversebits(0x28u); // 001ec0
        s43 = asuint(0.0f); // 001ec4
        if (ex) v53 = asuint(fmad(asfloat(0x3e8483efu), asfloat(v50), fneg(asfloat(v53)))); // 001ec8
        if (ex) v54 = asuint(mul_legacy(asfloat(0x3f7746eau), asfloat(v46))); // 001ed4
        if (ex) v56 = asuint(mul_legacy(asfloat(0x3f3504f1u), asfloat(v45))); // 001edc
        if (ex) v57 = v42; // 001ee4
        if (ex) v47 = asuint(mul_legacy(asfloat(0x39aaaaabu), asfloat(v47))); // 001ee8
        if (ex) v55 = asuint(fmad(asfloat(0x3d3504f3u), asfloat(v53), asfloat(v55))); // 001ef0
        if (ex) v54 = asuint(fmad(asfloat(0x3e8483efu), asfloat(v45), asfloat(v54))); // 001ef8
        if (ex) v53 = v43; // 001f00
        if (ex) v56 = asuint(fmad(asfloat(0xbf3504f5u), asfloat(v46), fneg(asfloat(v56)))); // 001f04
        if (ex) v47 = (m10 ? 0x3a800000u : v47); // 001f10
        if (ex) v53 = asuint(fmad(asfloat(0x3d3504f3u), asfloat(v54), asfloat(v53))); // 001f1c
        if (ex) v54 = v44; // 001f24
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v55), asfloat(v53)), 0.0f); v53 = asuint(t.x); } // 001f2c
        if (ex) v55 = asuint(mul_legacy(asfloat(0x3f3504f1u), asfloat(v50))); // 001f38
        if (ex) v54 = asuint(fmad(asfloat(0xbd3504f3u), asfloat(v48), asfloat(v54))); // 001f40
        if (ex) v55 = asuint(fmad(asfloat(0x3f3504f5u), asfloat(v52), fneg(asfloat(v55)))); // 001f48
        if (ex) v57 = asuint(fmad(asfloat(0x3dc2beedu), asfloat(v55), asfloat(v57))); // 001f54
        if (ex) v55 = v43; // 001f5c
        if (ex) v55 = asuint(fmad(asfloat(0x3dc2beedu), asfloat(v56), asfloat(v55))); // 001f60
        if (ex) v56 = v44; // 001f68
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v57), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 001f6c
        if (ex) v56 = asuint(fmad(asfloat(0xbdc2beedu), asfloat(v48), asfloat(v56))); // 001f78
        if (ex) v57 = v42; // 001f80
        vcc = ex && (asfloat(v54)>asfloat(v53)); // 001f88
        if (ex) v54 = (vcc ? 0x3f74afb1u : asuint(0.0f)); // 001f8c
        if (ex) v53 = asuint(mul_legacy(asfloat(v54), asfloat(v53))); // 001f98
        m12 = ex && (asfloat(v56)>asfloat(v55)); // 001fa0
        if (ex) v56 = (m12 ? 0x3f67a822u : asuint(0.0f)); // 001fa8
        if (ex) v53 = asuint(fmad(asfloat(v56), asfloat(v55), asfloat(v53))); // 001fb4
        if (ex) v55 = asuint(mul_legacy(asfloat(0x3e8483f2u), asfloat(v52))); // 001fb8
        if (ex) v54 = asuint(fadd(asfloat(v56), asfloat(v54))); // 001fc0
        if (ex) v56 = asuint(mul_legacy(asfloat(0x3e8483f2u), asfloat(v46))); // 001fc4
        if (ex) v55 = asuint(fmad(asfloat(0x3f7746eau), asfloat(v50), fneg(asfloat(v55)))); // 001fcc
        if (ex) v56 = asuint(fmad(asfloat(0x3f7746eau), asfloat(v45), asfloat(v56))); // 001fd8
        if (ex) v57 = asuint(fmad(asfloat(0x3e214c66u), asfloat(v55), asfloat(v57))); // 001fe0
        if (ex) v55 = v43; // 001fe8
        if (ex) v55 = asuint(fmad(asfloat(0x3e214c66u), asfloat(v56), asfloat(v55))); // 001fec
        if (ex) v56 = v44; // 001ff4
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v57), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 001ff8
        if (ex) v56 = asuint(fmad(asfloat(0xbe214c66u), asfloat(v48), asfloat(v56))); // 002004
        if (ex) v57 = v42; // 00200c
        m14 = ex && (asfloat(v56)>asfloat(v55)); // 002014
        if (ex) v56 = (m14 ? 0x3f57ace6u : asuint(0.0f)); // 00201c
        if (ex) v53 = asuint(fmad(asfloat(v56), asfloat(v55), asfloat(v53))); // 002028
        if (ex) v55 = asuint(mul_legacy(asfloat(0x3f7746e8u), asfloat(v50))); // 00202c
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v56))); // 002034
        if (ex) v56 = asuint(mul_legacy(asfloat(0x3f7746e8u), asfloat(v45))); // 002038
        if (ex) v55 = asuint(fmad(asfloat(0xbe8483fbu), asfloat(v52), fneg(asfloat(v55)))); // 002040
        if (ex) v56 = asuint(fmad(asfloat(0x3e8483fbu), asfloat(v46), fneg(asfloat(v56)))); // 00204c
        if (ex) v57 = asuint(fmad(asfloat(0x3e6b26a9u), asfloat(v55), asfloat(v57))); // 002058
        if (ex) v55 = v43; // 002060
        if (ex) v55 = asuint(fmad(asfloat(0x3e6b26a9u), asfloat(v56), asfloat(v55))); // 002064
        if (ex) v56 = v44; // 00206c
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v57), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 002070
        if (ex) v56 = asuint(fmad(asfloat(0xbe6b26a9u), asfloat(v48), asfloat(v56))); // 00207c
        if (ex) v57 = v42; // 002084
        m16 = ex && (asfloat(v56)>asfloat(v55)); // 00208c
        if (ex) v56 = (m16 ? 0x3f453656u : asuint(0.0f)); // 002094
        if (ex) v53 = asuint(fmad(asfloat(v56), asfloat(v55), asfloat(v53))); // 0020a0
        if (ex) v55 = asuint(mul_legacy(asfloat(0x3f3504f3u), asfloat(v52))); // 0020a4
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v56))); // 0020ac
        if (ex) v56 = asuint(mul_legacy(asfloat(0x3f3504f3u), asfloat(v46))); // 0020b0
        if (ex) v55 = asuint(fmad(asfloat(0x3f3504f4u), asfloat(v50), asfloat(v55))); // 0020b8
        if (ex) v56 = asuint(fmad(asfloat(0x3f3504f4u), asfloat(v45), fneg(asfloat(v56)))); // 0020c0
        if (ex) v57 = asuint(fmad(asfloat(0x3e9edebeu), asfloat(v55), asfloat(v57))); // 0020cc
        if (ex) v55 = v43; // 0020d4
        if (ex) v55 = asuint(fmad(asfloat(0x3e9edebeu), asfloat(v56), asfloat(v55))); // 0020d8
        if (ex) v56 = v44; // 0020e0
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v57), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 0020e4
        if (ex) v56 = asuint(fmad(asfloat(0xbe9edebeu), asfloat(v48), asfloat(v56))); // 0020f0
        if (ex) v57 = v42; // 0020f8
        m18 = ex && (asfloat(v56)>asfloat(v55)); // 002100
        if (ex) v56 = (m18 ? 0x3f3090a1u : asuint(0.0f)); // 002108
        if (ex) v53 = asuint(fmad(asfloat(v56), asfloat(v55), asfloat(v53))); // 002114
        if (ex) v55 = asuint(mul_legacy(asfloat(0x3e8483fdu), asfloat(v50))); // 002118
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v56))); // 002120
        if (ex) v56 = asuint(mul_legacy(asfloat(0x3e8483fdu), asfloat(v45))); // 002124
        if (ex) v55 = asuint(fmad(asfloat(0xbf7746e8u), asfloat(v52), fneg(asfloat(v55)))); // 00212c
        if (ex) v56 = asuint(fmad(asfloat(0x3f7746e8u), asfloat(v46), fneg(asfloat(v56)))); // 002138
        if (ex) v57 = asuint(fmad(asfloat(0x3ecc1ca0u), asfloat(v55), asfloat(v57))); // 002144
        if (ex) v55 = v43; // 00214c
        if (ex) v55 = asuint(fmad(asfloat(0x3ecc1ca0u), asfloat(v56), asfloat(v55))); // 002150
        if (ex) v56 = v44; // 002158
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v57), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 00215c
        if (ex) v56 = asuint(fmad(asfloat(0xbecc1ca0u), asfloat(v48), asfloat(v56))); // 002168
        if (ex) v57 = v42; // 002170
        m20 = ex && (asfloat(v56)>asfloat(v55)); // 002178
        if (ex) v56 = (m20 ? 0x3f19f1b0u : asuint(0.0f)); // 002180
        if (ex) v53 = asuint(fmad(asfloat(v56), asfloat(v55), asfloat(v53))); // 00218c
        if (ex) v55 = asuint(mul_legacy(asfloat(0x3e8483b2u), asfloat(v50))); // 002190
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v56))); // 002198
        if (ex) v56 = asuint(mul_legacy(asfloat(0x3e8483b2u), asfloat(v45))); // 00219c
        if (ex) v55 = asuint(fmad(asfloat(0x3f7746f2u), asfloat(v52), fneg(asfloat(v55)))); // 0021a4
        if (ex) v56 = asuint(fmad(asfloat(0xbf7746f2u), asfloat(v46), fneg(asfloat(v56)))); // 0021b0
        if (ex) v57 = asuint(fmad(asfloat(0x3efcfb72u), asfloat(v55), asfloat(v57))); // 0021bc
        if (ex) v55 = v43; // 0021c4
        if (ex) v55 = asuint(fmad(asfloat(0x3efcfb72u), asfloat(v56), asfloat(v55))); // 0021c8
        if (ex) v56 = v44; // 0021d0
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v57), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 0021d4
        if (ex) v56 = asuint(fmad(asfloat(0xbefcfb72u), asfloat(v48), asfloat(v56))); // 0021e0
        if (ex) v57 = v42; // 0021e8
        m22 = ex && (asfloat(v56)>asfloat(v55)); // 0021f0
        if (ex) v56 = (m22 ? 0x3f018247u : asuint(0.0f)); // 0021f8
        if (ex) v53 = asuint(fmad(asfloat(v56), asfloat(v55), asfloat(v53))); // 002204
        if (ex) v55 = asuint(mul_legacy(asfloat(0x3f3504f8u), asfloat(v52))); // 002208
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v56))); // 002210
        if (ex) v56 = asuint(mul_legacy(asfloat(0x3f3504f8u), asfloat(v46))); // 002214
        if (ex) v55 = asuint(fmad(asfloat(0x3f3504efu), asfloat(v50), fneg(asfloat(v55)))); // 00221c
        if (ex) v56 = asuint(fmad(asfloat(0x3f3504efu), asfloat(v45), asfloat(v56))); // 002228
        if (ex) v57 = asuint(fmad(asfloat(0x3f189d5fu), asfloat(v55), asfloat(v57))); // 002230
        if (ex) v55 = v43; // 002238
        if (ex) v55 = asuint(fmad(asfloat(0x3f189d5fu), asfloat(v56), asfloat(v55))); // 00223c
        if (ex) v56 = v44; // 002244
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v57), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 002248
        if (ex) v56 = asuint(fmad(asfloat(0xbf189d5fu), asfloat(v48), asfloat(v56))); // 002254
        if (ex) v57 = v42; // 00225c
        m24 = ex && (asfloat(v56)>asfloat(v55)); // 002264
        if (ex) v56 = (m24 ? 0x3ecec542u : asuint(0.0f)); // 00226c
        if (ex) v53 = asuint(fmad(asfloat(v56), asfloat(v55), asfloat(v53))); // 002278
        if (ex) v55 = asuint(mul_legacy(asfloat(0x3f7746e7u), asfloat(v50))); // 00227c
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v56))); // 002284
        if (ex) v56 = asuint(mul_legacy(asfloat(0x3f7746e7u), asfloat(v45))); // 002288
        if (ex) v55 = asuint(fmad(asfloat(0x3e848408u), asfloat(v52), fneg(asfloat(v55)))); // 002290
        if (ex) v56 = asuint(fmad(asfloat(0xbe848408u), asfloat(v46), fneg(asfloat(v56)))); // 00229c
        if (ex) v57 = asuint(fmad(asfloat(0x3f3452f1u), asfloat(v55), asfloat(v57))); // 0022a8
        if (ex) v55 = v43; // 0022b0
        if (ex) v55 = asuint(fmad(asfloat(0x3f3452f1u), asfloat(v56), asfloat(v55))); // 0022b4
        if (ex) v56 = v44; // 0022bc
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v57), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 0022c0
        if (ex) v56 = asuint(fmad(asfloat(0xbf3452f1u), asfloat(v48), asfloat(v56))); // 0022cc
        if (ex) v57 = v42; // 0022d4
        m26 = ex && (asfloat(v56)>asfloat(v55)); // 0022dc
        if (ex) v56 = (m26 ? 0x3e975a1eu : asuint(0.0f)); // 0022e4
        if (ex) v53 = asuint(fmad(asfloat(v56), asfloat(v55), asfloat(v53))); // 0022f0
        if (ex) v55 = asuint(mul_legacy(asfloat(0x3e848388u), asfloat(v52))); // 0022f4
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v56))); // 0022fc
        if (ex) v56 = asuint(mul_legacy(asfloat(0x3e848388u), asfloat(v46))); // 002300
        if (ex) v55 = asuint(fmad(asfloat(0x3f7746f8u), asfloat(v50), asfloat(v55))); // 002308
        if (ex) v56 = asuint(fmad(asfloat(0x3f7746f8u), asfloat(v45), fneg(asfloat(v56)))); // 002310
        if (ex) v57 = asuint(fmad(asfloat(0x3f518867u), asfloat(v55), asfloat(v57))); // 00231c
        if (ex) v55 = v43; // 002324
        if (ex) v55 = asuint(fmad(asfloat(0x3f518867u), asfloat(v56), asfloat(v55))); // 002328
        if (ex) v56 = v44; // 002330
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v57), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 002334
        if (ex) v56 = asuint(fmad(asfloat(0xbf518867u), asfloat(v48), asfloat(v56))); // 002340
        if (ex) v57 = v42; // 002348
        m28 = ex && (asfloat(v56)>asfloat(v55)); // 002350
        if (ex) v56 = (m28 ? 0x3e39de64u : asuint(0.0f)); // 002358
        if (ex) v53 = asuint(fmad(asfloat(v56), asfloat(v55), asfloat(v53))); // 002364
        if (ex) v55 = asuint(mul_legacy(asfloat(0x3f350507u), asfloat(v50))); // 002368
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v56))); // 002370
        if (ex) v56 = asuint(mul_legacy(asfloat(0x3f350507u), asfloat(v45))); // 002374
        if (ex) v55 = asuint(fmad(asfloat(0xbf3504e0u), asfloat(v52), fneg(asfloat(v55)))); // 00237c
        if (ex) v52 = asuint(mul_legacy(asfloat(0x3f7746e9u), asfloat(v52))); // 002388
        if (ex) v56 = asuint(fmad(asfloat(0x3f3504e0u), asfloat(v46), fneg(asfloat(v56)))); // 002390
        if (ex) v46 = asuint(mul_legacy(asfloat(0x3f7746e9u), asfloat(v46))); // 00239c
        if (ex) v57 = asuint(fmad(asfloat(0x3f702af7u), asfloat(v55), asfloat(v57))); // 0023a4
        if (ex) v55 = v43; // 0023ac
        if (ex) v52 = asuint(fmad(asfloat(0x3e8483f4u), asfloat(v50), asfloat(v52))); // 0023b0
        if (ex) v45 = asuint(fmad(asfloat(0x3e8483f4u), asfloat(v45), fneg(asfloat(v46)))); // 0023b8
        if (ex) v46 = v42; // 0023c4
        if (ex) v50 = v43; // 0023c8
        if (ex) v55 = asuint(fmad(asfloat(0x3f702af7u), asfloat(v56), asfloat(v55))); // 0023cc
        if (ex) v56 = v44; // 0023d4
        if (ex) v46 = asuint(fmad(asfloat(0x3f88152fu), asfloat(v52), asfloat(v46))); // 0023d8
        if (ex) v50 = asuint(fmad(asfloat(0x3f88152fu), asfloat(v45), asfloat(v50))); // 0023e0
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v57), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 0023e8
        if (ex) v56 = asuint(fmad(asfloat(0xbf702af7u), asfloat(v48), asfloat(v56))); // 0023f4
        if (ex) { float4 t = tex(list_word(0u, 0x360u)).SampleLevel(samp_2, float2(asfloat(v46), asfloat(v50)), 0.0f); v45 = asuint(t.x); } // 0023fc
        if (ex) v46 = v44; // 002408
        if (ex) v46 = asuint(fmad(asfloat(0xbf88152fu), asfloat(v48), asfloat(v46))); // 00240c
        m30 = ex && (asfloat(v56)>asfloat(v55)); // 002418
        m32 = ex && (asfloat(v46)>asfloat(v45)); // 002424
        if (ex) v56 = (m30 ? 0x3d7d5090u : asuint(0.0f)); // 00242c
        if (ex) v46 = (m32 ? 0xbd8152f0u : asuint(0.0f)); // 002438
        if (ex) v53 = asuint(fmad(asfloat(v56), asfloat(v55), asfloat(v53))); // 002444
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v56))); // 002448
        if (ex) v53 = asuint(fmad(asfloat(v46), asfloat(v45), asfloat(v53))); // 00244c
        if (ex) v45 = asuint(fadd(asfloat(v54), asfloat(v46))); // 002450
        if (ex) v46 = asuint(vmax(asfloat(0x3727c5acu), asfloat(v45))); // 002454
        m34 = ex && ((0.0f<asfloat(v45))||(0.0f>asfloat(v45))); // 00245c
        if (ex) v46 = asuint(rcp_(asfloat(v46))); // 002464
        if (ex) v46 = asuint(fmad(asfloat(v46), fneg(asfloat(v53)), asfloat(v44))); // 002468
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v49))); // 002470
        if (ex) v45 = (m34 ? v46 : asuint(0.0f)); // 002474
        if (ex) v45 = asuint(saturate(mul_legacy_strict(asfloat(v45), asfloat(v51)))); // 00247c
        if (ex) v45 = asuint(vmax(asfloat(0x3d000000u), asfloat(v45))); // 002484
        if (ex) v46 = asuint(mul_legacy(asfloat(v45), asfloat(v45))); // 00248c
        if (ex) v45 = asuint(saturate(mul_legacy(asfloat(0x40400000u), asfloat(v45)))); // 002490
        if (ex) v49 = asuint(vmin(asfloat(0x3affffffu), asfloat(v46))); // 00249c
        if (ex) v48 = asuint(rcp_(asfloat(v46))); // 0024a4
        if (ex) v40 = asuint(mul_legacy(asfloat(v45), asfloat(v40))); // 0024a8
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xba800000u), asfloat(v49)))); // 0024ac
        if (ex) v49 = (vcc ? asuint(0.0f) : v49); // 0024b8
        if (ex) v47 = asuint(fadd(asfloat(v49), asfloat(v47))); // 0024c0
        if (ex) v49 = asuint(vmin(asfloat(0x3c1425eeu), asfloat(v46))); // 0024c4
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xbaffffffu), asfloat(v49)))); // 0024cc
        if (ex) v49 = (m12 ? asuint(0.0f) : v49); // 0024d8
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 0024e0
        if (ex) v49 = asuint(vmin(asfloat(0x3ccb425eu), asfloat(v46))); // 0024e4
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xbc1425eeu), asfloat(v49)))); // 0024ec
        if (ex) v49 = (m14 ? asuint(0.0f) : v49); // 0024f8
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 002500
        if (ex) v49 = asuint(vmin(asfloat(0x3d580000u), asfloat(v46))); // 002504
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xbccb425eu), asfloat(v49)))); // 00250c
        if (ex) v49 = (m16 ? asuint(0.0f) : v49); // 002518
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 002520
        if (ex) v49 = asuint(vmin(asfloat(0x3dc52f69u), asfloat(v46))); // 002524
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xbd580000u), asfloat(v49)))); // 00252c
        if (ex) v49 = (m18 ? asuint(0.0f) : v49); // 002538
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 002540
        if (ex) v49 = asuint(vmin(asfloat(0x3e22bda2u), asfloat(v46))); // 002544
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xbdc52f69u), asfloat(v49)))); // 00254c
        if (ex) v49 = (m20 ? asuint(0.0f) : v49); // 002558
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 002560
        if (ex) v49 = asuint(vmin(asfloat(0x3e79ffffu), asfloat(v46))); // 002564
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xbe22bda2u), asfloat(v49)))); // 00256c
        if (ex) v49 = (m22 ? asuint(0.0f) : v49); // 002578
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 002580
        if (ex) v49 = asuint(vmin(asfloat(0x3eb5f683u), asfloat(v46))); // 002584
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xbe79ffffu), asfloat(v49)))); // 00258c
        if (ex) v49 = (m24 ? asuint(0.0f) : v49); // 002598
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 0025a0
        if (ex) v49 = asuint(vmin(asfloat(0x3efe097cu), asfloat(v46))); // 0025a4
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xbeb5f683u), asfloat(v49)))); // 0025ac
        if (ex) v49 = (m26 ? asuint(0.0f) : v49); // 0025b8
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 0025c0
        if (ex) v49 = asuint(vmin(asfloat(0x3f2b8001u), asfloat(v46))); // 0025c4
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xbefe097cu), asfloat(v49)))); // 0025cc
        if (ex) v49 = (m28 ? asuint(0.0f) : v49); // 0025d8
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 0025e0
        if (ex) v49 = asuint(vmin(asfloat(0x3f615096u), asfloat(v46))); // 0025e4
        if (ex) v46 = asuint(vmin(asfloat(0x3f90ad07u), asfloat(v46))); // 0025ec
        if (ex) v49 = asuint(saturate(fadd(asfloat(0xbf2b8001u), asfloat(v49)))); // 0025f4
        if (ex) v46 = asuint(saturate(fadd(asfloat(0xbf615096u), asfloat(v46)))); // 002600
        if (ex) v49 = (m30 ? asuint(0.0f) : v49); // 00260c
        if (ex) v46 = (m32 ? asuint(0.0f) : v46); // 002614
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 00261c
        if (ex) v46 = asuint(fadd(asfloat(v47), asfloat(v46))); // 002620
        if (ex) v46 = asuint(mul_legacy_strict(asfloat(v46), asfloat(v48))); // 002624
        if (ex) v41 = asuint(mul_legacy(asfloat(v46), asfloat(v41))); // 002628
        if (ex) v41 = (m10 ? v41 : v46); // 00262c
        if (ex) v51 = asuint(mul_legacy(asfloat(v41), asfloat(v41))); // 002634
        if (ex) v41 = asuint(fmad(asfloat(v41), -2.0f, asfloat(0x40400000u))); // 002638
        if (ex) v41 = asuint(fmad(asfloat(v51), asfloat(v41), fneg(asfloat(v51)))); // 002644
        if (ex) v51 = asuint(fmad(asfloat(v40), asfloat(v41), asfloat(v51))); // 00264c
    }
    live = live || j_02650; // 002650
    if (live) {
        ex = m46; // 002650
        if (ex) v48 = 0x1u; // 002654
        if (ex) v41 = v51; // 002658
    }
    live = live || j_0265c; // 00265c
    if (live) {
        ex = m44; // 00265c
        if (ex) v45 = asuint(1.0f); // 002660
        m0 = ex; // 002664
        m54 = m2; // 002668
        if (ex) v46 = v45; // 00266c
        if (ex) v47 = v45; // 002670
        ex = ex && (asfloat(v39)<asfloat(v44)); // 002674
        j_026ac = j_026ac || (!ex); live = !(!ex); // 002678
    }
    if (live) {
        s20 = 0x92u; // 002684
        s21 = 0xc00000u; // 002688
        s22 = 0x14500000u; // 002690
        s23 = asuint(0.0f); // 002698
        if (ex) { float4 t = tex(list_word(0u, 0x3e0u)).SampleLevel(samp_1, float2(asfloat(v42), asfloat(v43)), 0.0f); v45 = asuint(t.x); v46 = asuint(t.y); v47 = asuint(t.z); } // 0026a0
    }
    live = live || j_026ac; // 0026ac
    if (live) {
        ex = m0; // 0026ac
        if (ex) v39 = asuint(1.0f); // 0026b0
        if (ex) v40 = asuint(0.0f); // 0026b4
        vcc = ex && m78; scc = vcc; // 0026b8
        j_0270c = j_0270c || (!vcc); live = !(!vcc); // 0026bc
    }
    if (live) {
        if (ex) v13 = asuint(vmin(vmin(asfloat(v13), asfloat(v14)), asfloat(v15))); // 0026c0
        if (ex) v14 = uint(int(asfloat(s77))); // 0026c8
        if (ex) v13 = asuint(vmin(1.0f, asfloat(v13))); // 0026cc
        s0 = v14; // 0026d0 (uniform readfirstlane)
        if (ex) v14 = asuint(vmin(asfloat(v13), asfloat(v18))); // 0026d4
        scc = (s0 == 0x3u); // 0026d8
        m0 = scc ? ex : false; // 0026dc
        if (ex) v13 = (m0 ? v13 : v14); // 0026e0
        s0 = 0x41855556u; // 0026e8
        if (ex) v14 = asuint(saturate(fmad(asfloat(v13), asfloat(s0), asfloat(0xc0e00000u)))); // 0026f0
        if (ex) v39 = asuint(saturate(fmad(asfloat(v13), asfloat(s0), asfloat(0xc0c00000u)))); // 0026fc
        if (ex) v40 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 002708
    }
    live = live || j_0270c; // 00270c
    if (live) {
        if (ex) v18 = asuint(saturate(fadd(asfloat(v40), asfloat(v41)))); // 00270c
        if (ex) v41 = asuint(saturate(fadd(asfloat(v40), 1.0f))); // 002714
        if (ex) v13 = asuint(saturate(fadd(asfloat(v40), asfloat(v45)))); // 002720
        if (ex) v14 = asuint(saturate(fadd(asfloat(v40), asfloat(v46)))); // 002728
        if (ex) v15 = asuint(saturate(fadd(asfloat(v40), asfloat(v47)))); // 002730
        if (ex) v43 = asuint(mul_legacy(asfloat(v41), asfloat(v18))); // 002738
        j_02750 = true; live = false; // 00273c
    }
    live = live || j_02740; // 002740
    if (live) {
        if (ex) v39 = v43; // 002740
        if (ex) v15 = v13; // 002744
        if (ex) v14 = v13; // 002748
        if (ex) v48 = asuint(0.0f); // 00274c
    }
    live = live || j_02750; // 002750
    if (live) {
        vcc = ex && (asuint(0.0f)!=v48); // 002750
        if (ex) v18 = (vcc ? asuint(fneg(asfloat(0x00000001u))) : asuint(0.0f)); // 002754
        { bool t = m8; m0 = ex; ex = ex && t; scc = ex; } // 00275c
        j_027ac = j_027ac || (!ex); live = !(!ex); // 002760
    }
    if (live) {
        { uint2 w = raw_const(list_word(1u, 0x0u), view_shift(list_word(1u, 0x0u)), 272u); uint4 q = view_dword4(w, 0u); s8=q.x; s9=q.y; s10=q.z; s11=q.w; } // 002770
        if (ex) v40 = asuint(mul_legacy(asfloat(s9), asfloat(v6))); // 00277c
        if (ex) v40 = asuint(fmad(asfloat(s8), asfloat(v7), asfloat(v40))); // 002780
        if (ex) v40 = asuint(fmad(asfloat(s10), asfloat(v5), asfloat(v40))); // 002784
        if (ex) v40 = asuint(saturate(mul_legacy(asfloat(0x40a00000u), asfloat(v40)))); // 002788
        if (ex) v41 = asuint(fadd(fmul(-2.0f, asfloat(v40)), asfloat(0x40400000u))); // 002794
        if (ex) v40 = asuint(mul_legacy(asfloat(v40), asfloat(v40))); // 00279c
        if (ex) v40 = asuint(saturate(fmad(fneg(asfloat(v40)), asfloat(v41), 1.0f))); // 0027a0
        if (ex) v43 = asuint(mul_legacy(asfloat(v40), asfloat(v43))); // 0027a8
    }
    live = live || j_027ac; // 0027ac
    if (live) {
        ex = m0; // 0027ac
        if (ex) v20 = asuint(mul_legacy(asfloat(v43), asfloat(v20))); // 0027b0
        vcc = ex && (asfloat(0x38d1b717u)<asfloat(v43)); // 0027b4
        m28 = ex; // 0027bc
        if (ex) v20 = (vcc ? v20 : v43); // 0027c0
        ex = ex && (asfloat(0x38d1b717u)<asfloat(v20)); // 0027c4
        j_047e8 = j_047e8 || (!ex); live = !(!ex); // 0027cc
    }
    if (live) {
        if (ex) v39 = asuint(fsub(1.0f, asfloat(v39))); // 0027d0
        vcc = ex && !m88; scc = vcc; // 0027d4
        j_02b78 = j_02b78 || (!vcc); live = !(!vcc); // 0027d8
    }
    if (live) {
        m0 = spill_m0; // 0027e4
        scc = (s63 == asuint(0.0f)); // 0027f4
        if (ex) v40 = (m0 ? asuint(0.0f) : v39); // 0027f8
        j_02b80 = j_02b80 || (!scc); live = !(!scc); // 002800
    }
    if (live) {
        { uint2 w = raw_const(e_0_140, sh_0_140, 1532u); uint2 q = view_dword2(w, 0u); s0=q.x; s1=q.y; } // 002810
        if (ex) v41 = (s0 + v22); // 00281c
        if (ex) v42 = (s1 + v23); // 002820
        m0 = ex; // 002824
        if (ex) v41 = asuint(float(v41)); // 002828
        if (ex) v42 = asuint(float(v42)); // 00282c
        if (ex) v41 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v41))); // 002830
        if (ex) v42 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v42))); // 002838
        if (ex) v43 = asuint(fract_(asfloat(v41))); // 002840
        vcc = ex && (asfloat(v41)>=fneg(asfloat(v41))); // 002844
        if (ex) v41 = (vcc ? v43 : asuint(fneg(asfloat(v43)))); // 00284c
        if (ex) v43 = asuint(fract_(asfloat(v42))); // 002854
        vcc = ex && (asfloat(v42)>=fneg(asfloat(v42))); // 002858
        if (ex) v41 = asuint(mul_legacy(asfloat(0x40400000u), asfloat(v41))); // 002860
        if (ex) v42 = (vcc ? v43 : asuint(fneg(asfloat(v43)))); // 002868
        if (ex) v41 = asuint(fmad(asfloat(0x41100000u), asfloat(v42), asfloat(v41))); // 002870
        if (ex) v41 = uint(int(asfloat(v41))); // 002878
        if (ex) v41 = (s62 + v41); // 00287c
        if (ex) v42 = v41 % 9u; // 002880-002898 (Barrett mod 9)
        if (ex) v41 = 0x3f666666u; // 00289c
        ex = ex && (asuint(0.0f)!=v42); // 0028a4
        if (ex) v41 = ((v42 << (0x2u & 31u)) + 0x1cu); // 0028a8
        if (ex) v41 = (0x1cu & v41); // 0028b0
        if (ex) v41 = bfe_u32(0x18476352u, v41, 0x4u); // 0028b4
        if (ex) v41 = asuint(float(v41 & 0xffu)); // 0028c0
        if (ex) v41 = asuint(mul_legacy(asfloat(0x3dcccccdu), asfloat(v41))); // 0028c4
        ex = m0; // 0028cc
        if (ex) v42 = asuint(mul_legacy(0.5f, asfloat(v41))); // 0028d0
        if (ex) v43 = asuint(float(v22)); // 0028d4
        if (ex) v51 = (v22 >> (0x1u & 31u)); // 0028e0
        if (ex) v42 = asuint(trunc_(asfloat(v42))); // 0028e4
        if (ex) v45 = v43; // 0028e8
        if (ex) v47 = v43; // 0028ec
        if (ex) v41 = asuint(fmad(asfloat(v41), 0.5f, fneg(asfloat(v42)))); // 0028f0
        if (ex) v42 = asuint(float(v23)); // 0028f8
        if (ex) v44 = asuint(sin_turns(asfloat(v41))); // 0028fc
        if (ex) v46 = v42; // 002900
        if (ex) v48 = v42; // 002904
        if (ex) v41 = asuint(cos_turns(asfloat(v41))); // 002908
        if (ex) v47 = asuint(fmad(asfloat(0x3f866666u), asfloat(v44), asfloat(v47))); // 00290c
        if (ex) v46 = asuint(fmad(asfloat(0x3f866666u), asfloat(v44), asfloat(v46))); // 002914
        if (ex) v42 = asuint(fmad(asfloat(0xbf866666u), asfloat(v44), asfloat(v42))); // 00291c
        if (ex) v48 = asuint(fmad(asfloat(0x3f866666u), asfloat(v41), asfloat(v48))); // 002924
        if (ex) v45 = asuint(fmad(asfloat(0xbf866666u), asfloat(v41), asfloat(v45))); // 00292c
        if (ex) v43 = asuint(fmad(asfloat(0x3f866666u), asfloat(v41), asfloat(v43))); // 002934
        if (ex) v44 = uint(asfloat(v46)); // 00293c
        if (ex) v42 = uint(asfloat(v42)); // 002940
        if (ex) v46 = uint(asfloat(v48)); // 002944
        if (ex) v41 = uint(asfloat(v45)); // 002948
        if (ex) v45 = uint(asfloat(v47)); // 00294c
        if (ex) v43 = uint(asfloat(v43)); // 002950
        if (ex) v44 = (v44 >> (0x1u & 31u)); // 002954
        if (ex) v46 = (v46 >> (0x1u & 31u)); // 002958
        if (ex) v41 = (v41 >> (0x1u & 31u)); // 00295c
        if (ex) v45 = (v45 >> (0x1u & 31u)); // 002960
        if (ex) v42 = (v42 >> (0x1u & 31u)); // 002964
        if (ex) v43 = (v43 >> (0x1u & 31u)); // 002968
        if (ex) { float4 t = tex(list_word(0u, 0x6a0u)).Load(int3(uint2(v41, v44), 0)); v47 = asuint(t.x); } // 002970
        if (ex) { float4 t = tex(list_word(0u, 0x6a0u)).Load(int3(uint2(v45, v46), 0)); v48 = asuint(t.x); } // 00297c
        if (ex) { float4 t = tex(list_word(0u, 0x6a0u)).Load(int3(uint2(v43, v42), 0)); v49 = asuint(t.x); } // 002988
        if (ex) { float4 t = tex(list_word(0u, 0x6a0u)).Load(int3(uint2(v41, v42), 0)); v50 = asuint(t.x); } // 002994
        if (ex) { float4 t = tex(list_word(0u, 0x6e0u)).Load(int3(uint2(v45, v46), 0)); v45 = asuint(t.x); } // 0029a0
        if (ex) { float4 t = tex(list_word(0u, 0x6e0u)).Load(int3(uint2(v41, v44), 0)); v44 = asuint(t.x); } // 0029ac
        if (ex) { float4 t = tex(list_word(0u, 0x6e0u)).Load(int3(uint2(v43, v42), 0)); v43 = asuint(t.x); } // 0029b8
        if (ex) v46 = (v23 >> (0x1u & 31u)); // 0029c4
        if (ex) { float4 t = tex(list_word(0u, 0x6e0u)).Load(int3(uint2(v41, v42), 0)); v41 = asuint(t.x); } // 0029c8
        if (ex) { float4 t = tex(list_word(0u, 0x6e0u)).Load(int3(uint2(v51, v46), 0)); v42 = asuint(t.x); } // 0029d4
        if (ex) v47 = asuint(rcp_(abs(asfloat(v47)))); // 0029e4
        if (ex) v46 = asuint(rcp_(abs(asfloat(v48)))); // 0029f0
        if (ex) v51 = bfe_u32(v44, 0xdu, 0x1u); // 0029fc
        if (ex) v44 = asuint(float(v44 & 0xffu)); // 002a04
        if (ex) v52 = bfe_u32(v43, 0xdu, 0x1u); // 002a0c
        if (ex) v43 = asuint(float(v43 & 0xffu)); // 002a14
        if (ex) v48 = asuint(rcp_(abs(asfloat(v49)))); // 002a18
        if (ex) v47 = asuint(fmad(fneg(abs(asfloat(v38))), asfloat(v47), 1.0f)); // 002a20
        if (ex) v51 = asuint(float(v51 & 0xffu)); // 002a28
        if (ex) v44 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v44))); // 002a2c
        if (ex) v53 = bfe_u32(v41, 0xdu, 0x1u); // 002a38
        if (ex) v49 = asuint(rcp_(abs(asfloat(v50)))); // 002a40
        if (ex) v46 = asuint(fmad(fneg(abs(asfloat(v38))), asfloat(v46), 1.0f)); // 002a48
        if (ex) v50 = asuint(float(v45 & 0xffu)); // 002a50
        m8 = ex && (asfloat(0x3d99999au)>abs(asfloat(v47))); // 002a54
        if (ex) v45 = bfe_u32(v45, 0xdu, 0x1u); // 002a60
        if (ex) v47 = asuint(fmad(fneg(abs(asfloat(v38))), asfloat(v48), 1.0f)); // 002a68
        m0 = ex && (asfloat(0x3d99999au)>abs(asfloat(v46))); // 002a70
        if (ex) v46 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v50))); // 002a7c
        if (ex) v48 = (m8 ? asuint(1.0f) : asuint(0.0f)); // 002a84
        if (ex) v45 = asuint(float(v45 & 0xffu)); // 002a8c
        if (ex) v38 = asuint(fmad(fneg(abs(asfloat(v38))), asfloat(v49), 1.0f)); // 002a90
        if (ex) v50 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 002a98
        m0 = ex && (asfloat(0x3d99999au)>abs(asfloat(v47))); // 002aa0
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v46))); // 002aac
        if (ex) v45 = asuint(fadd(asfloat(v51), asfloat(v45))); // 002ab0
        if (ex) v51 = asuint(float(v52 & 0xffu)); // 002ab4
        if (ex) v47 = asuint(fadd(asfloat(v48), asfloat(v50))); // 002ab8
        if (ex) v49 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 002abc
        m0 = ex && (asfloat(0x3d99999au)>abs(asfloat(v38))); // 002ac4
        if (ex) v38 = asuint(float(v41 & 0xffu)); // 002ad0
        if (ex) v41 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v43))); // 002ad4
        if (ex) v43 = asuint(mul_legacy(asfloat(v44), asfloat(v44))); // 002adc
        if (ex) v44 = asuint(mul_legacy(asfloat(v46), asfloat(v50))); // 002ae0
        if (ex) v46 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 002ae4
        if (ex) v47 = asuint(fadd(asfloat(v47), asfloat(v49))); // 002aec
        if (ex) v50 = (v42 >> (0xdu & 31u)); // 002af4
        if (ex) v52 = asuint(float(v53 & 0xffu)); // 002af8
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v51))); // 002afc
        if (ex) v42 = asuint(float(v42 & 0xffu)); // 002b00
        if (ex) v38 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v38))); // 002b04
        if (ex) v44 = asuint(fmad(asfloat(v43), asfloat(v48), asfloat(v44))); // 002b0c
        if (ex) v43 = asuint(fadd(asfloat(v47), asfloat(v46))); // 002b10
        if (ex) v41 = asuint(mul_legacy(asfloat(v41), asfloat(v41))); // 002b14
        if (ex) v47 = (0x1u & v50); // 002b18
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v52))); // 002b1c
        if (ex) v42 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v42))); // 002b20
        if (ex) v38 = asuint(mul_legacy(asfloat(v38), asfloat(v38))); // 002b28
        if (ex) v44 = asuint(fmad(asfloat(v41), asfloat(v49), asfloat(v44))); // 002b2c
        if (ex) v48 = asuint(rcp_(asfloat(v43))); // 002b30
        vcc = ex && (0x1u==v47); // 002b34
        m8 = ex && (0.0f<asfloat(v45)); // 002b38
        if (ex) v41 = asuint(mul_legacy(asfloat(v42), asfloat(v42))); // 002b40
        if (ex) v44 = asuint(fmad(asfloat(v38), asfloat(v46), asfloat(v44))); // 002b44
        vcc = vcc || m8; scc = vcc; // 002b48
        m8 = ex && (0.0f==asfloat(v43)); // 002b4c
        if (ex) v38 = (vcc ? asuint(0.0f) : v41); // 002b54
        if (ex) v41 = asuint(mul_legacy_strict(asfloat(v44), asfloat(v48))); // 002b5c
        if (ex) v38 = (m8 ? v38 : v41); // 002b60
        if (ex) v40 = asuint(saturate(fadd(asfloat(v38), asfloat(v40)))); // 002b68
        if (ex) v40 = (vcc ? v38 : v40); // 002b70
        j_02ba8 = true; live = false; // 002b74
    }
    live = live || j_02b78; // 002b78
    if (live) {
        if (ex) v38 = v20; // 002b78
        j_02bb8 = true; live = false; // 002b7c
    }
    live = live || j_02b80; // 002b80
    if (live) {
        if (ex) { float4 t = tex(list_word(0u, 0x6e0u)).Load(int3(uint2(v22, v23), 0)); v38 = asuint(t.x); } // 002b84
        if (ex) v38 = asuint(float(v38 & 0xffu)); // 002b94
        if (ex) v38 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v38))); // 002b98
        if (ex) v40 = asuint(saturate(fmad(asfloat(v38), asfloat(v38), asfloat(v40)))); // 002ba0
    }
    live = live || j_02ba8; // 002ba8
    if (live) {
        if (ex) v41 = asuint(mul_legacy(asfloat(v40), asfloat(v20))); // 002ba8
        if (ex) v38 = asuint(mul_legacy(asfloat(v40), asfloat(v20))); // 002bac
        if (ex) v20 = v41; // 002bb0
    }
    live = live || j_02bb8; // 002bb8
    if (live) {
        vcc = ex && (asfloat(0x38d1b717u)<asfloat(v20)); // 002bb8
        m8 = ex && (asfloat(0x38d1b717u)<asfloat(v38)); // 002bc0
        m0 = vcc || m8; scc = m0; // 002bcc
        { bool t = m0; m30 = ex; ex = ex && t; scc = ex; } // 002bd0
        j_047e8 = j_047e8 || (!ex); live = !(!ex); // 002bd4
    }
    if (live) {
        if (ex) v40 = (0x3u & v11); // 002be8
        if (ex) v38 = asuint(saturate(fadd(fmul(asfloat(v39), -2.0f), 1.0f))); // 002bec
        m10 = ex && (asuint(0.0f)!=v37); // 002bf4
        if (ex) v37 = asuint(mul_legacy(asfloat(v7), asfloat(v2))); // 002bfc
        if (ex) v39 = asuint(mul_legacy(asfloat(v6), asfloat(v2))); // 002c00
        vcc = ex && (0x1u==v40); // 002c04
        if (ex) v44 = asuint(mul_legacy(asfloat(v5), asfloat(v2))); // 002c08
        if (ex) v43 = v8; // 002c0c
        m8 = ex && (0.0f==asfloat(v38)); // 002c10
        if (ex) v42 = v9; // 002c18
        if (ex) v41 = v10; // 002c1c
        m0 = vcc || m10; scc = m0; // 002c20
        vcc = m0 && m8; scc = vcc; // 002c24
        { uint2 w = cbv_at(e_1_120, 96u); uint4 q = view_dword4(w, 0u); s12=q.x; s13=q.y; s14=q.z; s15=q.w; } // 002c2c
        { uint2 w = cbv_at(e_1_120, 296u); s20 = view_dword(w, 0u); } // 002c34
        { uint2 w = raw_const(list_word(1u, 0x0u), view_shift(list_word(1u, 0x0u)), 272u); uint4 q = view_dword4(w, 0u); s16=q.x; s17=q.y; s18=q.z; s19=q.w; } // 002c3c
        if (ex) v43 = asuint(fmad(asfloat(s15), asfloat(v37), asfloat(v43))); // 002c48
        if (ex) v42 = asuint(fmad(asfloat(s15), asfloat(v39), asfloat(v42))); // 002c4c
        if (ex) v41 = asuint(fmad(asfloat(s15), asfloat(v44), asfloat(v41))); // 002c50
        scc = (s20 != asuint(0.0f)); // 002c54
        m32 = scc ? ex : false; // 002c58
        { bool t = vcc; m0 = ex; ex = ex && t; scc = ex; } // 002c5c
        j_02c80 = j_02c80 || (!ex); live = !(!ex); // 002c60
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 184u); s15 = view_dword(w, 0u); } // 002c70
        if (ex) v37 = s15; // 002c7c
    }
    live = live || j_02c80; // 002c80
    if (live) {
        ex = m0 && !ex; scc = ex; // 002c80
        j_02ca8 = j_02ca8 || (!ex); live = !(!ex); // 002c84
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 116u); s15 = view_dword(w, 0u); } // 002c94
        if (ex) v37 = asuint(fmad(asfloat(s15), asfloat(v38), asfloat(s13))); // 002ca0
    }
    live = live || j_02ca8; // 002ca8
    if (live) {
        ex = m0; // 002ca8
        if (ex) v40 = s12; // 002cac
        if (ex) v39 = s14; // 002cb0
        { bool t = vcc; m0 = ex; ex = ex && t; scc = ex; } // 002cb4
        j_02cd8 = j_02cd8 || (!ex); live = !(!ex); // 002cb8
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 152u); s12 = view_dword(w, 0u); } // 002cc8
        if (ex) v39 = s12; // 002cd4
    }
    live = live || j_02cd8; // 002cd8
    if (live) {
        ex = m0 && !ex; scc = ex; // 002cd8
        j_02cfc = j_02cfc || (!ex); live = !(!ex); // 002cdc
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 120u); s12 = view_dword(w, 0u); } // 002cec
        if (ex) v39 = asuint(fmad(asfloat(s12), asfloat(v38), asfloat(v39))); // 002cf8
    }
    live = live || j_02cfc; // 002cfc
    if (live) {
        ex = m0; // 002cfc
        { uint2 w = cbv_at(e_1_120, 240u); uint4 q = view_dword4(w, 0u); s12=q.x; s13=q.y; s14=q.z; s15=q.w; } // 002d0c
        { bool t = vcc; m0 = ex; ex = ex && t; scc = ex; } // 002d14
        j_02d24 = j_02d24 || (!ex); live = !(!ex); // 002d18
    }
    if (live) {
        if (ex) v44 = s14; // 002d20
    }
    live = live || j_02d24; // 002d24
    if (live) {
        ex = m0 && !ex; scc = ex; // 002d24
        j_02d38 = j_02d38 || (!ex); live = !(!ex); // 002d28
    }
    if (live) {
        if (ex) v44 = asuint(fmad(asfloat(s13), asfloat(v38), asfloat(s12))); // 002d30
    }
    live = live || j_02d38; // 002d38
    if (live) {
        ex = m0; // 002d38
        { bool t = vcc; m0 = ex; ex = ex && t; scc = ex; } // 002d3c
        j_02d64 = j_02d64 || (!ex); live = !(!ex); // 002d40
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 180u); s12 = view_dword(w, 0u); } // 002d54
        if (ex) v40 = s12; // 002d60
    }
    live = live || j_02d64; // 002d64
    if (live) {
        ex = m0 && !ex; scc = ex; // 002d64
        j_02d8c = j_02d8c || (!ex); live = !(!ex); // 002d68
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 112u); s12 = view_dword(w, 0u); } // 002d7c
        if (ex) v40 = asuint(fmad(asfloat(s12), asfloat(v38), asfloat(v40))); // 002d88
    }
    live = live || j_02d8c; // 002d8c
    if (live) {
        ex = m0; // 002d8c
        m0 = (m8 != true); scc = m0; // 002d90
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 002d94
        j_02e00 = j_02e00 || (!ex); live = !(!ex); // 002d98
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 256u); uint4 q = view_dword4(w, 0u); s12=q.x; s13=q.y; s14=q.z; s15=q.w; } // 002da8
        if (ex) v45 = asuint(fsub(asfloat(s13), asfloat(s12))); // 002db4
        { uint2 w = cbv_at(e_1_120, 272u); s13 = view_dword(w, 0u); } // 002dbc
        if (ex) v46 = asuint(fsub(asfloat(v2), asfloat(s12))); // 002dc4
        if (ex) v47 = asuint(fsub(asfloat(s14), asfloat(v44))); // 002dc8
        if (ex) v48 = asuint(fsub(asfloat(s15), asfloat(v40))); // 002dcc
        if (ex) v45 = asuint(rcp_(asfloat(v45))); // 002dd0
        if (ex) v45 = asuint(saturate(mul_legacy_strict(asfloat(v46), asfloat(v45)))); // 002dd4
        if (ex) v46 = asuint(mul_legacy(asfloat(v45), asfloat(v45))); // 002ddc
        if (ex) v45 = asuint(fadd(fmul(-2.0f, asfloat(v45)), asfloat(0x40400000u))); // 002de0
        if (ex) v49 = asuint(fsub(asfloat(s13), asfloat(v39))); // 002dec
        if (ex) v45 = asuint(mul_legacy(asfloat(v46), asfloat(v45))); // 002df0
        if (ex) v39 = asuint(fmad(asfloat(v49), asfloat(v45), asfloat(v39))); // 002df4
        if (ex) v40 = asuint(fmad(asfloat(v48), asfloat(v45), asfloat(v40))); // 002df8
        if (ex) v44 = asuint(fmad(asfloat(v45), asfloat(v47), asfloat(v44))); // 002dfc
    }
    live = live || j_02e00; // 002e00
    if (live) {
        ex = m0; // 002e00
        if (ex) v45 = 0x3f666666u; // 002e04
        m0 = (m10 != true); scc = m0; // 002e0c
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 002e10
        j_02e38 = j_02e38 || (!ex); live = !(!ex); // 002e14
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 276u); s10 = view_dword(w, 0u); } // 002e28
        if (ex) v45 = s10; // 002e34
    }
    live = live || j_02e38; // 002e38
    if (live) {
        ex = m0; // 002e38
        if (ex) v46 = (v11 >> (0x6u & 31u)); // 002e3c
        if (ex) v46 = (0x1u & v46); // 002e40
        m10 = ex && (0x1u==v46); // 002e44
        m0 = m10 || vcc; scc = m0; // 002e4c
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 002e50
        j_02e94 = j_02e94 || (!ex); live = !(!ex); // 002e54
    }
    if (live) {
        if (ex) v46 = asuint(mul_legacy(asfloat(v16), asfloat(v6))); // 002e58
        s10 = 0x3ba3d70au; // 002e5c
        if (ex) v47 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v36), asfloat(s10))); // 002e64
        if (ex) v46 = asuint(fmad(asfloat(v19), asfloat(v7), asfloat(v46))); // 002e70
        if (ex) v46 = asuint(fmad(asfloat(v17), asfloat(v5), asfloat(v46))); // 002e74
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v46))); // 002e78
        if (ex) v46 = asuint(saturate(fmad(fneg(asfloat(v46)), asfloat(v46), 1.0f))); // 002e7c
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v47))); // 002e84
        if (ex) v43 = asuint(fmad(asfloat(v46), asfloat(v19), asfloat(v43))); // 002e88
        if (ex) v42 = asuint(fmad(asfloat(v46), asfloat(v16), asfloat(v42))); // 002e8c
        if (ex) v41 = asuint(fmad(asfloat(v46), asfloat(v17), asfloat(v41))); // 002e90
    }
    live = live || j_02e94; // 002e94
    if (live) {
        ex = m0 && !ex; scc = ex; // 002e94
        j_02f10 = j_02f10 || (!ex); live = !(!ex); // 002e98
    }
    if (live) {
        if (ex) v46 = (0xc20u & v12); // 002e9c
        m2 = spill_m4; // 002ea4
        m12 = ex && (0x5u!=v21); // 002eb8
        m10 = ex && (asuint(0.0f)==v46); // 002ec0
        m2 = m2 && m10; scc = m2; // 002ec8
        m2 = m2 && m12; scc = m2; // 002ecc
        { bool t = m2; m2 = ex; ex = ex && t; scc = ex; } // 002ed0
        if (ex) v46 = asuint(mul_legacy(asfloat(v16), asfloat(v6))); // 002ed4
        s10 = 0x3ba3d70au; // 002ed8
        if (ex) v47 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v36), asfloat(s10))); // 002ee0
        if (ex) v46 = asuint(fmad(asfloat(v19), asfloat(v7), asfloat(v46))); // 002eec
        if (ex) v46 = asuint(fmad(asfloat(v17), asfloat(v5), asfloat(v46))); // 002ef0
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v46))); // 002ef4
        if (ex) v46 = asuint(saturate(fmad(fneg(asfloat(v46)), asfloat(v46), 1.0f))); // 002ef8
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v47))); // 002f00
        if (ex) v43 = asuint(fmad(asfloat(v46), asfloat(v19), asfloat(v43))); // 002f04
        if (ex) v42 = asuint(fmad(asfloat(v46), asfloat(v16), asfloat(v42))); // 002f08
        if (ex) v41 = asuint(fmad(asfloat(v46), asfloat(v17), asfloat(v41))); // 002f0c
    }
    live = live || j_02f10; // 002f10
    if (live) {
        ex = m0; // 002f10
        if (ex) v46 = 0x3ecccccdu; // 002f20
        if (ex) v46 = (vcc ? v46 : 0x40200000u); // 002f28
        if (ex) v46 = asuint(vmax(asfloat(v2), asfloat(v46))); // 002f30
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v40))); // 002f34
        if (ex) v40 = asuint(sqrt_(asfloat(v39))); // 002f38
        { uint2 w = cbv_at(e_1_120, 252u); s10 = view_dword(w, 0u); } // 002f40
        { bool t = m8; m0 = ex; ex = ex && t; scc = ex; } // 002f48
        j_02f6c = j_02f6c || (!ex); live = !(!ex); // 002f4c
    }
    if (live) {
        if (ex) v38 = 0x3e4ccccdu; // 002f50
        if (ex) v38 = (vcc ? v38 : 0x41000000u); // 002f58
        if (ex) v38 = asuint(vmin(asfloat(v38), asfloat(v46))); // 002f60
        if (ex) v46 = s10; // 002f68
    }
    live = live || j_02f6c; // 002f6c
    if (live) {
        ex = m0 && !ex; scc = ex; // 002f6c
        j_02fb0 = j_02fb0 || (!ex); live = !(!ex); // 002f70
    }
    if (live) {
        if (ex) v39 = asuint(fmad(asfloat(0x3f266666u), asfloat(v38), 1.0f)); // 002f74
        s2 = s10 & 0xffffffefu; scc = (s2 != 0u); // 002f84
        if (ex) v47 = s2; // 002f8c
        m2 = ex && (asfloat(v38)>asfloat(v36)); // 002f90
        if (ex) v39 = asuint(fmad(asfloat(v46), asfloat(v39), asfloat(0xc1000000u))); // 002f98
        if (ex) v46 = (m2 ? v47 : s10); // 002fa0
        if (ex) v38 = asuint(fmad(asfloat(v39), asfloat(v38), asfloat(0x41000000u))); // 002fa8
    }
    live = live || j_02fb0; // 002fb0
    if (live) {
        ex = m0; // 002fb0
        if (ex) v39 = asuint(mul_legacy(asfloat(s17), asfloat(v6))); // 002fb4
        if (ex) v50 = (0xfffffffdu + v21); // 002fb8
        if (ex) v47 = asuint(mul_legacy(asfloat(s16), asfloat(v38))); // 002fbc
        if (ex) v49 = asuint(mul_legacy(asfloat(s17), asfloat(v38))); // 002fc0
        if (ex) v48 = asuint(mul_legacy(asfloat(s18), asfloat(v38))); // 002fc4
        if (ex) v39 = asuint(fmad(asfloat(s16), asfloat(v7), asfloat(v39))); // 002fc8
        m2 = ex && (0x1u<v50); // 002fcc
        m0 = (vcc != true); scc = m0; // 002fd4
        if (ex) v39 = asuint(fmad(asfloat(s18), asfloat(v5), asfloat(v39))); // 002fd8
        m0 = m2 && m0; scc = m0; // 002fdc
        m8 = ex && (asfloat(0x80000000u)>asfloat(v39)); // 002fe0
        if (ex) v39 = 0x3c4ccccdu; // 002fec
        if (ex) v38 = (m8 ? asuint(1.0f) : asuint(0.0f)); // 002ff4
        { bool t = m0; m0 = ex; ex = ex && t; scc = ex; } // 002ffc
        j_03024 = j_03024 || (!ex); live = !(!ex); // 003000
    }
    if (live) {
        { uint2 w = cbv_at(e_1_120, 156u); s2 = view_dword(w, 0u); } // 003014
        if (ex) v39 = s2; // 003020
    }
    live = live || j_03024; // 003024
    if (live) {
        ex = m0; // 003024
        if (ex) v47 = asuint(fsub(asfloat(v43), asfloat(v47))); // 003034
        if (ex) v50 = asuint(fsub(asfloat(v42), asfloat(v49))); // 003038
        if (ex) v48 = asuint(fsub(asfloat(v41), asfloat(v48))); // 00303c
        if (ex) v53 = 0x40c00000u; // 003040
        if (ex) v55 = v4; // 003048
        if (ex) v60 = (v46 >> (0x9u & 31u)); // 00304c
        { uint2 w = cbv_at(e_1_120, 496u); ByteAddressBuffer _b = heap_bab(w.x); uint _o = w.y << 2u; uint4 q0=_b.Load4(_o), q1=_b.Load4(_o+16u), q2=_b.Load4(_o+32u), q3=_b.Load4(_o+48u); s8=q0.x;s9=q0.y;s10=q0.z;s11=q0.w;s12=q1.x;s13=q1.y;s14=q1.z;s15=q1.w;s16=q2.x;s17=q2.y;s18=q2.z;s19=q2.w;s20=q3.x;s21=q3.y;s22=q3.z;s23=q3.w; } // 003054
        if (ex) v49 = asuint(mul_legacy(asfloat(s11), asfloat(v47))); // 003068
        if (ex) v51 = asuint(mul_legacy(asfloat(s9), asfloat(v47))); // 00306c
        if (ex) v52 = asuint(mul_legacy(asfloat(s8), asfloat(v47))); // 003070
        { uint2 w = cbv_at(list_word(1u, 0x100u), 360u); uint2 q = view_dword2(w, 0u); s8=q.x; s9=q.y; } // 003074
        { uint2 w = cbv_at(list_word(1u, 0x100u), 392u); uint2 q = view_dword2(w, 0u); s0=q.x; s1=q.y; } // 00307c
        if (ex) v49 = asuint(fmad(asfloat(s15), asfloat(v50), asfloat(v49))); // 003084
        if (ex) v51 = asuint(fmad(asfloat(s13), asfloat(v50), asfloat(v51))); // 003088
        if (ex) v52 = asuint(fmad(asfloat(s12), asfloat(v50), asfloat(v52))); // 00308c
        { uint2 w = cbv_at(list_word(1u, 0x100u), 376u); uint2 q = view_dword2(w, 0u); s12=q.x; s13=q.y; } // 003090
        { uint2 w = cbv_at(list_word(1u, 0x100u), 408u); uint2 q = view_dword2(w, 0u); s2=q.x; s3=q.y; } // 003098
        if (ex) v49 = asuint(fmad(asfloat(s19), asfloat(v48), asfloat(v49))); // 0030a0
        if (ex) v51 = asuint(fmad(asfloat(s17), asfloat(v48), asfloat(v51))); // 0030a4
        if (ex) v52 = asuint(fmad(asfloat(s16), asfloat(v48), asfloat(v52))); // 0030a8
        if (ex) v47 = asuint(mul_legacy(asfloat(s10), asfloat(v47))); // 0030ac
        if (ex) v54 = asuint(fadd(asfloat(s23), asfloat(v49))); // 0030b0
        if (ex) v51 = asuint(fsub(fneg(asfloat(s21)), asfloat(v51))); // 0030b4
        if (ex) v49 = (vcc ? v53 : 0x42000000u); // 0030bc
        if (ex) v52 = asuint(fadd(asfloat(s20), asfloat(v52))); // 0030c4
        if (ex) v47 = asuint(fmad(asfloat(s14), asfloat(v50), asfloat(v47))); // 0030c8
        if (ex) v57 = asuint(rcp_(asfloat(v54))); // 0030cc
        if (ex) v58 = asuint(fmul(fadd(asfloat(v51), asfloat(v54)), 0.5f)); // 0030d0
        if (ex) v51 = asuint(mul_legacy(asfloat(s9), asfloat(v43))); // 0030dc
        if (ex) v59 = asuint(fmul(fadd(asfloat(v52), asfloat(v54)), 0.5f)); // 0030e0
        if (ex) v49 = asuint(rcp_(asfloat(v49))); // 0030e8
        if (ex) v43 = asuint(mul_legacy(asfloat(s8), asfloat(v43))); // 0030ec
        if (ex) v47 = asuint(fmad(asfloat(s18), asfloat(v48), asfloat(v47))); // 0030f0
        if (ex) v51 = asuint(fmad(asfloat(s13), asfloat(v42), asfloat(v51))); // 0030f4
        if (ex) v54 = v3; // 0030f8
        if (ex) v52 = asuint(fmad(asfloat(v58), asfloat(v57), fneg(asfloat(v4)))); // 0030fc
        if (ex) v53 = asuint(fmad(asfloat(v59), asfloat(v57), fneg(asfloat(v3)))); // 003104
        if (ex) v43 = asuint(fmad(asfloat(s12), asfloat(v42), asfloat(v43))); // 00310c
        if (ex) v51 = asuint(fmad(asfloat(s1), asfloat(v41), asfloat(v51))); // 003110
        if (ex) v52 = asuint(mul_legacy_strict(asfloat(v52), asfloat(v49))); // 003114
        if (ex) v53 = asuint(mul_legacy_strict(asfloat(v53), asfloat(v49))); // 003118
        if (ex) v43 = asuint(fmad(asfloat(s0), asfloat(v41), asfloat(v43))); // 00311c
        if (ex) v42 = asuint(fadd(asfloat(s3), asfloat(v51))); // 003120
        m0 = ex; // 003124
        if (ex) v50 = asuint(mul_legacy(asfloat(s65), asfloat(v52))); // 003128
        if (ex) v48 = asuint(mul_legacy(asfloat(s64), asfloat(v53))); // 00312c
        if (ex) v43 = asuint(fadd(asfloat(s2), asfloat(v43))); // 003130
        if (ex) v41 = asuint(rcp_(asfloat(v42))); // 003134
        if (ex) v42 = asuint(fadd(asfloat(s22), asfloat(v47))); // 003138
        if (ex) v50 = asuint(mul_legacy(asfloat(v50), asfloat(v50))); // 00313c
        if (ex) v47 = (m32 ? asuint(2.0f) : asuint(1.0f)); // 003140
        if (ex) v56 = asuint(mul_legacy_strict(asfloat(v42), asfloat(v57))); // 003148
        if (ex) v50 = asuint(fmad(asfloat(v48), asfloat(v48), asfloat(v50))); // 00314c
        if (ex) v48 = asuint(mul_legacy_strict(asfloat(v58), asfloat(v57))); // 003150
        if (ex) v51 = asuint(mul_legacy_strict(asfloat(v43), asfloat(v41))); // 003154
        if (ex) v41 = asuint(fmad(asfloat(v41), fneg(asfloat(v43)), asfloat(v56))); // 003158
        if (ex) v42 = asuint(rsq_safe(asfloat(v50))); // 003160
        if (ex) v43 = asuint(mul_legacy(asfloat(v53), asfloat(v47))); // 003164
        if (ex) v50 = asuint(mul_legacy_strict(asfloat(v41), asfloat(v49))); // 003168
        if (ex) v41 = asuint(mul_legacy(asfloat(v50), asfloat(v47))); // 00316c
        if (ex) v54 = asuint(fmad(asfloat(v43), asfloat(v42), asfloat(v54))); // 003170
        if (ex) v43 = asuint(mul_legacy(asfloat(v52), asfloat(v47))); // 003174
        if (ex) v47 = asuint(mul_legacy_strict(asfloat(v59), asfloat(v57))); // 003178
        if (ex) v57 = (0x1u & v60); // 00317c
        if (ex) v51 = asuint(fmad(asfloat(v41), asfloat(v42), asfloat(v51))); // 003180
        if (ex) v41 = (v46 >> (0x2u & 31u)); // 003184
        if (ex) v55 = asuint(fmad(asfloat(v43), asfloat(v42), asfloat(v55))); // 003188
        if (ex) v42 = 0x3f933333u; // 00318c
        if (ex) v43 = 0xffffffffu; // 003194
        if (ex) v41 = (0x1u & v41); // 003198
        m2 = ex && (0x1u==v41); // 00319c
        if (ex) v41 = (vcc ? v42 : 0x3fa00000u); // 0031a4
        if (ex) v42 = asuint(1.0f); // 0031ac
        if (ex) v44 = (m2 ? v44 : v37); // 0031b0
        if (ex) v45 = (m2 ? v45 : v40); // 0031b8
        ex = ex && (0x1u==v57); // 0031c0
        if (ex) v42 = asuint(fsub(asfloat(v56), asfloat(v51))); // 0031c4
        if (ex) v43 = asuint(fsub(asfloat(v51), asfloat(v42))); // 0031c8
        if (ex) v42 = asuint(vmax(abs(asfloat(v42)), asfloat(v43))); // 0031cc
        if (ex) v43 = asuint(0.0f); // 0031d4
        ex = m0; // 0031d8
        if (ex) v57 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v54))); // 0031e4
        if (ex) v58 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v55))); // 0031ec
        if (ex) v59 = (0x20u & v46); // 0031f4
        if (ex) v56 = asuint(fmad(asfloat(v50), asfloat(v36), asfloat(v51))); // 0031f8
        m32 = ex; // 003200
        { uint2 w = cbv_at(list_word(0u, 0x880u), 536u); s0 = view_dword(w, 0u); } // 003208
        s8 = 0x1b6u; // 003210
        s9 = 0xc00000u; // 003214
        s10 = reversebits(0x28u); // 00321c
        s11 = asuint(0.0f); // 003220
        s0 = s0 << (0x5u & 31u); scc = (s0 != 0u); // 003228
        heap0_slot = min(s0 >> 5u, TITLE_SLOTS_END); // 00322c
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v57), asfloat(v58)), 0.0f); v57 = asuint(t.x); } // 003238
        vcc = ex && (0.0f>asfloat(v57)); // 003248
        if (ex) v58 = (0x7fffffffu & v57); // 00324c
        if (ex) v57 = (vcc ? v40 : v45); // 003254
        ex = ex && (asuint(0.0f)==v59); // 003258
        j_03d70 = j_03d70 || (!ex); live = !(!ex); // 00325c
    }
    if (live) {
        m0 = ex; // 003260
        ex = ex && (0xffffffffu==v43); // 003264
        j_032ac = j_032ac || (!ex); live = !(!ex); // 003268
    }
    if (live) {
        if (ex) v47 = asuint(fadd(asfloat(s51), 1.0f)); // 00326c
        if (ex) v48 = (vcc ? v44 : v37); // 003274
        m8 = ex; // 003278
        if (ex) v59 = asuint(fsub(asfloat(v47), asfloat(v58))); // 00327c
        if (ex) v60 = asuint(fsub(asfloat(v47), asfloat(v56))); // 003280
        if (ex) v47 = asuint(1.0f); // 003284
        if (ex) v48 = asuint(mul_legacy(asfloat(v48), asfloat(v59))); // 003288
        ex = ex && (asfloat(v60)<asfloat(v48)); // 00328c
        m2 = ex && (asfloat(v58)<asfloat(v56)); // 003290
        if (ex) v47 = (m2 ? asuint(0.0f) : asuint(-1.0f)); // 003298
        if (ex) v47 = asuint(fmad(asfloat(v47), asfloat(v57), 1.0f)); // 0032a0
        ex = m8; // 0032a8
    }
    live = live || j_032ac; // 0032ac
    if (live) {
        ex = m0 && !ex; scc = ex; // 0032ac
        if (ex) v56 = asuint(fmad(asfloat(v42), asfloat(v49), asfloat(v56))); // 0032b0
        if (ex) v47 = asuint(mul_legacy_strict(asfloat(v42), asfloat(v49))); // 0032b4
        if (ex) v48 = asuint(fsub(asfloat(v56), asfloat(v58))); // 0032b8
        if (ex) v56 = asuint(fsub(1.0f, asfloat(v57))); // 0032bc
        m2 = ex && (abs(asfloat(v48))<asfloat(v47)); // 0032c0
        if (ex) v47 = (m2 ? v56 : asuint(1.0f)); // 0032c8
        ex = m0; // 0032d0
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v53))); // 0032d4
        if (ex) v53 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 0032d8
        if (ex) v55 = asuint(fadd(asfloat(v55), asfloat(v52))); // 0032dc
        if (ex) v56 = asuint(mul_legacy(asfloat(v52), asfloat(v41))); // 0032e0
        s8 = 0x1b6u; // 0032e4
        s9 = 0xc00000u; // 0032e8
        if (ex) v48 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v54))); // 0032f0
        s10 = reversebits(0x28u); // 0032f8
        if (ex) v52 = asuint(fmad(asfloat(v56), asfloat(v36), asfloat(v55))); // 0032fc
        s11 = asuint(0.0f); // 003304
        if (ex) v51 = asuint(fadd(asfloat(v51), asfloat(v50))); // 003308
        if (ex) v57 = asuint(mul_legacy(asfloat(v50), asfloat(v41))); // 00330c
        m0 = ex; // 003310
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v48), asfloat(v52)), 0.0f); v52 = asuint(t.x); } // 003314
        if (ex) v48 = asuint(mul_legacy_strict(asfloat(v49), asfloat(v41))); // 003320
        if (ex) v49 = asuint(fmad(asfloat(v57), asfloat(v36), asfloat(v51))); // 003324
        m2 = ex && (0.0f>asfloat(v52)); // 003330
        if (ex) v52 = (0x7fffffffu & v52); // 003338
        if (ex) v50 = (m2 ? v40 : v45); // 003340
        ex = ex && (0xffffffffu==v43); // 003348
        j_03394 = j_03394 || (!ex); live = !(!ex); // 00334c
    }
    if (live) {
        if (ex) v58 = asuint(fadd(asfloat(s51), 1.0f)); // 003350
        if (ex) v59 = (m2 ? v44 : v37); // 003358
        m8 = ex; // 003360
        if (ex) v60 = asuint(fsub(asfloat(v58), asfloat(v52))); // 003364
        if (ex) v61 = asuint(fsub(asfloat(v58), asfloat(v49))); // 003368
        if (ex) v58 = asuint(1.0f); // 00336c
        if (ex) v59 = asuint(mul_legacy(asfloat(v59), asfloat(v60))); // 003370
        ex = ex && (asfloat(v61)<asfloat(v59)); // 003374
        m2 = ex && (asfloat(v52)<asfloat(v49)); // 003378
        if (ex) v49 = (m2 ? asuint(0.0f) : asuint(-1.0f)); // 003380
        if (ex) v58 = asuint(fmad(asfloat(v49), asfloat(v50), 1.0f)); // 003388
        ex = m8; // 003390
    }
    live = live || j_03394; // 003394
    if (live) {
        ex = m0 && !ex; scc = ex; // 003394
        if (ex) v49 = asuint(fmad(asfloat(v42), asfloat(v48), asfloat(v49))); // 003398
        if (ex) v58 = asuint(mul_legacy(asfloat(v42), asfloat(v48))); // 00339c
        if (ex) v50 = asuint(fsub(1.0f, asfloat(v50))); // 0033a0
        if (ex) v49 = asuint(fsub(asfloat(v49), asfloat(v52))); // 0033a4
        m2 = ex && (abs(asfloat(v49))<asfloat(v58)); // 0033a8
        if (ex) v58 = (m2 ? v50 : asuint(1.0f)); // 0033b0
        ex = m0; // 0033b8
        if (ex) v49 = asuint(fadd(asfloat(v54), asfloat(v53))); // 0033bc
        if (ex) v52 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 0033c0
        if (ex) v50 = asuint(fadd(asfloat(v55), asfloat(v56))); // 0033c4
        if (ex) v53 = asuint(mul_legacy(asfloat(v56), asfloat(v41))); // 0033c8
        s8 = 0x1b6u; // 0033cc
        s9 = 0xc00000u; // 0033d0
        if (ex) v54 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v49))); // 0033d8
        s10 = reversebits(0x28u); // 0033e0
        if (ex) v55 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v50))); // 0033e4
        s11 = asuint(0.0f); // 0033ec
        if (ex) v51 = asuint(fadd(asfloat(v51), asfloat(v57))); // 0033f0
        if (ex) v47 = asuint(mul_legacy(asfloat(v58), asfloat(v47))); // 0033f4
        m0 = ex; // 0033f8
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v54), asfloat(v55)), 0.0f); v56 = asuint(t.x); } // 0033fc
        if (ex) v54 = asuint(mul_legacy(asfloat(v57), asfloat(v41))); // 003408
        if (ex) v55 = asuint(mul_legacy(asfloat(v48), asfloat(v41))); // 00340c
        if (ex) v48 = asuint(fmad(asfloat(v54), asfloat(v36), asfloat(v51))); // 003410
        m2 = ex && (0.0f>asfloat(v56)); // 00341c
        if (ex) v57 = (0x7fffffffu & v56); // 003424
        if (ex) v56 = (m2 ? v40 : v45); // 00342c
        ex = ex && (0xffffffffu==v43); // 003434
        j_03480 = j_03480 || (!ex); live = !(!ex); // 003438
    }
    if (live) {
        if (ex) v58 = asuint(fadd(asfloat(s51), 1.0f)); // 00343c
        if (ex) v59 = (m2 ? v44 : v37); // 003444
        m8 = ex; // 00344c
        if (ex) v60 = asuint(fsub(asfloat(v58), asfloat(v57))); // 003450
        if (ex) v58 = asuint(fsub(asfloat(v58), asfloat(v48))); // 003454
        if (ex) v59 = asuint(mul_legacy(asfloat(v59), asfloat(v60))); // 003458
        if (ex) v60 = asuint(1.0f); // 00345c
        ex = ex && (asfloat(v58)<asfloat(v59)); // 003460
        m2 = ex && (asfloat(v57)<asfloat(v48)); // 003464
        if (ex) v48 = (m2 ? asuint(0.0f) : asuint(-1.0f)); // 00346c
        if (ex) v60 = asuint(fmad(asfloat(v48), asfloat(v56), 1.0f)); // 003474
        ex = m8; // 00347c
    }
    live = live || j_03480; // 003480
    if (live) {
        ex = m0 && !ex; scc = ex; // 003480
        if (ex) v48 = asuint(fmad(asfloat(v42), asfloat(v55), asfloat(v48))); // 003484
        if (ex) v58 = asuint(mul_legacy(asfloat(v42), asfloat(v55))); // 003488
        if (ex) v56 = asuint(fsub(1.0f, asfloat(v56))); // 00348c
        if (ex) v48 = asuint(fsub(asfloat(v48), asfloat(v57))); // 003490
        m2 = ex && (abs(asfloat(v48))<asfloat(v58)); // 003494
        if (ex) v60 = (m2 ? v56 : asuint(1.0f)); // 00349c
        ex = m0; // 0034a4
        if (ex) v57 = asuint(fadd(asfloat(v50), asfloat(v53))); // 0034a8
        if (ex) v56 = asuint(fadd(asfloat(v49), asfloat(v52))); // 0034ac
        if (ex) v58 = asuint(mul_legacy(asfloat(v52), asfloat(v41))); // 0034b0
        if (ex) v59 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 0034b4
        s8 = 0x1b6u; // 0034b8
        s9 = 0xc00000u; // 0034bc
        s10 = reversebits(0x28u); // 0034c4
        if (ex) v48 = asuint(fmad(asfloat(v58), asfloat(v36), asfloat(v56))); // 0034c8
        if (ex) v49 = asuint(fmad(asfloat(v59), asfloat(v36), asfloat(v57))); // 0034d0
        s11 = asuint(0.0f); // 0034d8
        if (ex) v47 = asuint(mul_legacy(asfloat(v47), asfloat(v60))); // 0034dc
        if (ex) v50 = asuint(mul_legacy(asfloat(v55), asfloat(v41))); // 0034e0
        m0 = ex; // 0034e4
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v48), asfloat(v49)), 0.0f); v52 = asuint(t.x); } // 0034e8
        if (ex) v48 = asuint(fadd(asfloat(v51), asfloat(v54))); // 0034f4
        if (ex) v49 = asuint(mul_legacy(asfloat(v54), asfloat(v41))); // 0034f8
        if (ex) v51 = asuint(fmad(asfloat(v49), asfloat(v36), asfloat(v48))); // 0034fc
        m2 = ex && (0.0f>asfloat(v52)); // 003508
        if (ex) v53 = (0x7fffffffu & v52); // 003510
        if (ex) v52 = (m2 ? v40 : v45); // 003518
        ex = ex && (0xffffffffu==v43); // 003520
        j_0356c = j_0356c || (!ex); live = !(!ex); // 003524
    }
    if (live) {
        if (ex) v54 = asuint(fadd(asfloat(s51), 1.0f)); // 003528
        if (ex) v55 = (m2 ? v44 : v37); // 003530
        m8 = ex; // 003538
        if (ex) v60 = asuint(fsub(asfloat(v54), asfloat(v53))); // 00353c
        if (ex) v54 = asuint(fsub(asfloat(v54), asfloat(v51))); // 003540
        if (ex) v60 = asuint(mul_legacy(asfloat(v55), asfloat(v60))); // 003544
        if (ex) v55 = asuint(1.0f); // 003548
        ex = ex && (asfloat(v54)<asfloat(v60)); // 00354c
        m2 = ex && (asfloat(v53)<asfloat(v51)); // 003550
        if (ex) v51 = (m2 ? asuint(0.0f) : asuint(-1.0f)); // 003558
        if (ex) v55 = asuint(fmad(asfloat(v51), asfloat(v52), 1.0f)); // 003560
        ex = m8; // 003568
    }
    live = live || j_0356c; // 00356c
    if (live) {
        ex = m0 && !ex; scc = ex; // 00356c
        if (ex) v51 = asuint(fmad(asfloat(v42), asfloat(v50), asfloat(v51))); // 003570
        if (ex) v54 = asuint(mul_legacy(asfloat(v42), asfloat(v50))); // 003574
        if (ex) v52 = asuint(fsub(1.0f, asfloat(v52))); // 003578
        if (ex) v51 = asuint(fsub(asfloat(v51), asfloat(v53))); // 00357c
        m2 = ex && (abs(asfloat(v51))<asfloat(v54)); // 003580
        if (ex) v55 = (m2 ? v52 : asuint(1.0f)); // 003588
        ex = m0; // 003590
        if (ex) v51 = asuint(fadd(asfloat(v56), asfloat(v58))); // 003594
        if (ex) v53 = asuint(mul_legacy(asfloat(v58), asfloat(v41))); // 003598
        if (ex) v52 = asuint(fadd(asfloat(v57), asfloat(v59))); // 00359c
        if (ex) v54 = asuint(mul_legacy(asfloat(v59), asfloat(v41))); // 0035a0
        s8 = 0x1b6u; // 0035a4
        s9 = 0xc00000u; // 0035a8
        if (ex) v56 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v51))); // 0035b0
        s10 = reversebits(0x28u); // 0035b8
        if (ex) v57 = asuint(fmad(asfloat(v54), asfloat(v36), asfloat(v52))); // 0035bc
        s11 = asuint(0.0f); // 0035c4
        if (ex) v46 = (0x10u & v46); // 0035c8
        if (ex) v48 = asuint(fadd(asfloat(v48), asfloat(v49))); // 0035cc
        if (ex) v49 = asuint(mul_legacy(asfloat(v49), asfloat(v41))); // 0035d0
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v56), asfloat(v57)), 0.0f); v56 = asuint(t.x); } // 0035d4
        m2 = ex && (asuint(0.0f)==v46); // 0035e0
        m8 = ex && (0.0f>asfloat(v56)); // 0035ec
        if (ex) v57 = (0x7fffffffu & v56); // 0035f4
        m0 = m2 || m8; scc = m0; // 0035fc
        if (ex) v46 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 003600
        m0 = ex; // 003608
        if (ex) v58 = asuint(mul_legacy(asfloat(v46), asfloat(v45))); // 00360c
        if (ex) v46 = asuint(mul_legacy(asfloat(v47), asfloat(v55))); // 003610
        if (ex) v47 = asuint(mul_legacy(asfloat(v50), asfloat(v41))); // 003614
        if (ex) v50 = asuint(fmad(asfloat(v49), asfloat(v36), asfloat(v48))); // 003618
        if (ex) v56 = (m8 ? v40 : v58); // 003620
        ex = ex && (0xffffffffu==v43); // 003628
        j_03674 = j_03674 || (!ex); live = !(!ex); // 00362c
    }
    if (live) {
        if (ex) v55 = asuint(fadd(asfloat(s51), 1.0f)); // 003630
        if (ex) v58 = (m8 ? v44 : v37); // 003638
        m10 = ex; // 003640
        if (ex) v59 = asuint(fsub(asfloat(v55), asfloat(v57))); // 003644
        if (ex) v60 = asuint(fsub(asfloat(v55), asfloat(v50))); // 003648
        if (ex) v55 = asuint(1.0f); // 00364c
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 003650
        ex = ex && (asfloat(v60)<asfloat(v58)); // 003654
        m8 = ex && (asfloat(v57)<asfloat(v50)); // 003658
        if (ex) v50 = (m8 ? asuint(0.0f) : asuint(-1.0f)); // 003660
        if (ex) v55 = asuint(fmad(asfloat(v56), asfloat(v50), 1.0f)); // 003668
        ex = m10; // 003670
    }
    live = live || j_03674; // 003674
    if (live) {
        ex = m0 && !ex; scc = ex; // 003674
        if (ex) v50 = asuint(fmad(asfloat(v42), asfloat(v47), asfloat(v50))); // 003678
        if (ex) v55 = asuint(mul_legacy(asfloat(v42), asfloat(v47))); // 00367c
        if (ex) v56 = asuint(fsub(1.0f, asfloat(v56))); // 003680
        if (ex) v50 = asuint(fsub(asfloat(v50), asfloat(v57))); // 003684
        m8 = ex && (abs(asfloat(v50))<asfloat(v55)); // 003688
        if (ex) v55 = (m8 ? v56 : asuint(1.0f)); // 003690
        ex = m0; // 003698
        if (ex) v50 = asuint(fadd(asfloat(v51), asfloat(v53))); // 00369c
        if (ex) v51 = asuint(fadd(asfloat(v52), asfloat(v54))); // 0036a0
        if (ex) v52 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 0036a4
        if (ex) v53 = asuint(mul_legacy(asfloat(v54), asfloat(v41))); // 0036a8
        s8 = 0x1b6u; // 0036ac
        s9 = 0xc00000u; // 0036b0
        s10 = reversebits(0x28u); // 0036b8
        if (ex) v54 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v50))); // 0036bc
        if (ex) v56 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v51))); // 0036c4
        s11 = asuint(0.0f); // 0036cc
        if (ex) v48 = asuint(fadd(asfloat(v48), asfloat(v49))); // 0036d0
        if (ex) v49 = asuint(mul_legacy(asfloat(v49), asfloat(v41))); // 0036d4
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v55))); // 0036d8
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v54), asfloat(v56)), 0.0f); v54 = asuint(t.x); } // 0036dc
        if (ex) v47 = asuint(mul_legacy(asfloat(v47), asfloat(v41))); // 0036e8
        m8 = ex && (0.0f>asfloat(v54)); // 0036f0
        if (ex) v57 = (0x7fffffffu & v54); // 0036f8
        m0 = m2 || m8; scc = m0; // 003700
        if (ex) v56 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 003704
        m0 = ex; // 00370c
        if (ex) v58 = asuint(mul_legacy(asfloat(v56), asfloat(v45))); // 003710
        if (ex) v56 = asuint(fmad(asfloat(v49), asfloat(v36), asfloat(v48))); // 003714
        if (ex) v55 = (m8 ? v40 : v58); // 00371c
        ex = ex && (0xffffffffu==v43); // 003724
        j_03770 = j_03770 || (!ex); live = !(!ex); // 003728
    }
    if (live) {
        if (ex) v54 = asuint(fadd(asfloat(s51), 1.0f)); // 00372c
        if (ex) v58 = (m8 ? v44 : v37); // 003734
        m10 = ex; // 00373c
        if (ex) v59 = asuint(fsub(asfloat(v54), asfloat(v57))); // 003740
        if (ex) v60 = asuint(fsub(asfloat(v54), asfloat(v56))); // 003744
        if (ex) v54 = asuint(1.0f); // 003748
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 00374c
        ex = ex && (asfloat(v60)<asfloat(v58)); // 003750
        m8 = ex && (asfloat(v57)<asfloat(v56)); // 003754
        if (ex) v54 = (m8 ? asuint(0.0f) : asuint(-1.0f)); // 00375c
        if (ex) v54 = asuint(fmad(asfloat(v55), asfloat(v54), 1.0f)); // 003764
        ex = m10; // 00376c
    }
    live = live || j_03770; // 003770
    if (live) {
        ex = m0 && !ex; scc = ex; // 003770
        if (ex) v56 = asuint(fmad(asfloat(v42), asfloat(v47), asfloat(v56))); // 003774
        if (ex) v54 = asuint(mul_legacy(asfloat(v42), asfloat(v47))); // 003778
        if (ex) v55 = asuint(fsub(1.0f, asfloat(v55))); // 00377c
        if (ex) v56 = asuint(fsub(asfloat(v56), asfloat(v57))); // 003780
        m8 = ex && (abs(asfloat(v56))<asfloat(v54)); // 003784
        if (ex) v54 = (m8 ? v55 : asuint(1.0f)); // 00378c
        ex = m0; // 003794
        if (ex) v50 = asuint(fadd(asfloat(v50), asfloat(v52))); // 003798
        if (ex) v51 = asuint(fadd(asfloat(v51), asfloat(v53))); // 00379c
        if (ex) v52 = asuint(mul_legacy(asfloat(v52), asfloat(v41))); // 0037a0
        if (ex) v53 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 0037a4
        s8 = 0x1b6u; // 0037a8
        s9 = 0xc00000u; // 0037ac
        s10 = reversebits(0x28u); // 0037b4
        if (ex) v55 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v50))); // 0037b8
        if (ex) v56 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v51))); // 0037c0
        s11 = asuint(0.0f); // 0037c8
        if (ex) v48 = asuint(fadd(asfloat(v48), asfloat(v49))); // 0037cc
        if (ex) v49 = asuint(mul_legacy(asfloat(v49), asfloat(v41))); // 0037d0
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v54))); // 0037d4
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v55), asfloat(v56)), 0.0f); v56 = asuint(t.x); } // 0037d8
        if (ex) v47 = asuint(mul_legacy(asfloat(v47), asfloat(v41))); // 0037e4
        m8 = ex && (0.0f>asfloat(v56)); // 0037ec
        if (ex) v57 = (0x7fffffffu & v56); // 0037f4
        m0 = m2 || m8; scc = m0; // 0037fc
        if (ex) v55 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 003800
        m0 = ex; // 003808
        if (ex) v58 = asuint(mul_legacy(asfloat(v55), asfloat(v45))); // 00380c
        if (ex) v55 = asuint(fmad(asfloat(v49), asfloat(v36), asfloat(v48))); // 003810
        if (ex) v56 = (m8 ? v40 : v58); // 003818
        ex = ex && (0xffffffffu==v43); // 003820
        j_0386c = j_0386c || (!ex); live = !(!ex); // 003824
    }
    if (live) {
        if (ex) v54 = asuint(fadd(asfloat(s51), 1.0f)); // 003828
        if (ex) v58 = (m8 ? v44 : v37); // 003830
        m10 = ex; // 003838
        if (ex) v59 = asuint(fsub(asfloat(v54), asfloat(v57))); // 00383c
        if (ex) v60 = asuint(fsub(asfloat(v54), asfloat(v55))); // 003840
        if (ex) v54 = asuint(1.0f); // 003844
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 003848
        ex = ex && (asfloat(v60)<asfloat(v58)); // 00384c
        m8 = ex && (asfloat(v57)<asfloat(v55)); // 003850
        if (ex) v54 = (m8 ? asuint(0.0f) : asuint(-1.0f)); // 003858
        if (ex) v54 = asuint(fmad(asfloat(v56), asfloat(v54), 1.0f)); // 003860
        ex = m10; // 003868
    }
    live = live || j_0386c; // 00386c
    if (live) {
        ex = m0 && !ex; scc = ex; // 00386c
        if (ex) v55 = asuint(fmad(asfloat(v42), asfloat(v47), asfloat(v55))); // 003870
        if (ex) v54 = asuint(mul_legacy(asfloat(v42), asfloat(v47))); // 003874
        if (ex) v56 = asuint(fsub(1.0f, asfloat(v56))); // 003878
        if (ex) v55 = asuint(fsub(asfloat(v55), asfloat(v57))); // 00387c
        m8 = ex && (abs(asfloat(v55))<asfloat(v54)); // 003880
        if (ex) v54 = (m8 ? v56 : asuint(1.0f)); // 003888
        ex = m0; // 003890
        if (ex) v50 = asuint(fadd(asfloat(v50), asfloat(v52))); // 003894
        if (ex) v51 = asuint(fadd(asfloat(v51), asfloat(v53))); // 003898
        if (ex) v52 = asuint(mul_legacy(asfloat(v52), asfloat(v41))); // 00389c
        if (ex) v53 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 0038a0
        s8 = 0x1b6u; // 0038a4
        s9 = 0xc00000u; // 0038a8
        s10 = reversebits(0x28u); // 0038b0
        if (ex) v55 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v50))); // 0038b4
        if (ex) v56 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v51))); // 0038bc
        s11 = asuint(0.0f); // 0038c4
        if (ex) v48 = asuint(fadd(asfloat(v48), asfloat(v49))); // 0038c8
        if (ex) v49 = asuint(mul_legacy(asfloat(v49), asfloat(v41))); // 0038cc
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v54))); // 0038d0
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v55), asfloat(v56)), 0.0f); v55 = asuint(t.x); } // 0038d4
        if (ex) v47 = asuint(mul_legacy(asfloat(v47), asfloat(v41))); // 0038e0
        m8 = ex && (0.0f>asfloat(v55)); // 0038e8
        if (ex) v57 = (0x7fffffffu & v55); // 0038f0
        m0 = m2 || m8; scc = m0; // 0038f8
        if (ex) v56 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 0038fc
        m0 = ex; // 003904
        if (ex) v58 = asuint(mul_legacy(asfloat(v56), asfloat(v45))); // 003908
        if (ex) v56 = asuint(fmad(asfloat(v49), asfloat(v36), asfloat(v48))); // 00390c
        if (ex) v55 = (m8 ? v40 : v58); // 003914
        ex = ex && (0xffffffffu==v43); // 00391c
        j_03968 = j_03968 || (!ex); live = !(!ex); // 003920
    }
    if (live) {
        if (ex) v54 = asuint(fadd(asfloat(s51), 1.0f)); // 003924
        if (ex) v58 = (m8 ? v44 : v37); // 00392c
        m10 = ex; // 003934
        if (ex) v59 = asuint(fsub(asfloat(v54), asfloat(v57))); // 003938
        if (ex) v60 = asuint(fsub(asfloat(v54), asfloat(v56))); // 00393c
        if (ex) v54 = asuint(1.0f); // 003940
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 003944
        ex = ex && (asfloat(v60)<asfloat(v58)); // 003948
        m8 = ex && (asfloat(v57)<asfloat(v56)); // 00394c
        if (ex) v54 = (m8 ? asuint(0.0f) : asuint(-1.0f)); // 003954
        if (ex) v54 = asuint(fmad(asfloat(v55), asfloat(v54), 1.0f)); // 00395c
        ex = m10; // 003964
    }
    live = live || j_03968; // 003968
    if (live) {
        ex = m0 && !ex; scc = ex; // 003968
        if (ex) v56 = asuint(fmad(asfloat(v42), asfloat(v47), asfloat(v56))); // 00396c
        if (ex) v54 = asuint(mul_legacy(asfloat(v42), asfloat(v47))); // 003970
        if (ex) v55 = asuint(fsub(1.0f, asfloat(v55))); // 003974
        if (ex) v56 = asuint(fsub(asfloat(v56), asfloat(v57))); // 003978
        m8 = ex && (abs(asfloat(v56))<asfloat(v54)); // 00397c
        if (ex) v54 = (m8 ? v55 : asuint(1.0f)); // 003984
        ex = m0; // 00398c
        if (ex) v50 = asuint(fadd(asfloat(v50), asfloat(v52))); // 003990
        if (ex) v51 = asuint(fadd(asfloat(v51), asfloat(v53))); // 003994
        if (ex) v52 = asuint(mul_legacy(asfloat(v52), asfloat(v41))); // 003998
        if (ex) v53 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 00399c
        s8 = 0x1b6u; // 0039a0
        s9 = 0xc00000u; // 0039a4
        s10 = reversebits(0x28u); // 0039ac
        if (ex) v55 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v50))); // 0039b0
        if (ex) v56 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v51))); // 0039b8
        s11 = asuint(0.0f); // 0039c0
        if (ex) v48 = asuint(fadd(asfloat(v48), asfloat(v49))); // 0039c4
        if (ex) v49 = asuint(mul_legacy(asfloat(v49), asfloat(v41))); // 0039c8
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v54))); // 0039cc
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v55), asfloat(v56)), 0.0f); v55 = asuint(t.x); } // 0039d0
        if (ex) v47 = asuint(mul_legacy(asfloat(v47), asfloat(v41))); // 0039dc
        if (ex) v54 = asuint(fmad(asfloat(v49), asfloat(v36), asfloat(v48))); // 0039e0
        m8 = ex && (0.0f>asfloat(v55)); // 0039ec
        if (ex) v57 = (0x7fffffffu & v55); // 0039f4
        m0 = m2 || m8; scc = m0; // 0039fc
        if (ex) v56 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 003a00
        m0 = ex; // 003a08
        if (ex) v56 = asuint(mul_legacy(asfloat(v56), asfloat(v45))); // 003a0c
        if (ex) v55 = (m8 ? v40 : v56); // 003a10
        ex = ex && (0xffffffffu==v43); // 003a18
        j_03a64 = j_03a64 || (!ex); live = !(!ex); // 003a1c
    }
    if (live) {
        if (ex) v56 = asuint(fadd(asfloat(s51), 1.0f)); // 003a20
        if (ex) v58 = (m8 ? v44 : v37); // 003a28
        m10 = ex; // 003a30
        if (ex) v59 = asuint(fsub(asfloat(v56), asfloat(v57))); // 003a34
        if (ex) v60 = asuint(fsub(asfloat(v56), asfloat(v54))); // 003a38
        if (ex) v56 = asuint(1.0f); // 003a3c
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 003a40
        ex = ex && (asfloat(v60)<asfloat(v58)); // 003a44
        m8 = ex && (asfloat(v57)<asfloat(v54)); // 003a48
        if (ex) v54 = (m8 ? asuint(0.0f) : asuint(-1.0f)); // 003a50
        if (ex) v56 = asuint(fmad(asfloat(v55), asfloat(v54), 1.0f)); // 003a58
        ex = m10; // 003a60
    }
    live = live || j_03a64; // 003a64
    if (live) {
        ex = m0 && !ex; scc = ex; // 003a64
        if (ex) v54 = asuint(fmad(asfloat(v42), asfloat(v47), asfloat(v54))); // 003a68
        if (ex) v56 = asuint(mul_legacy(asfloat(v42), asfloat(v47))); // 003a6c
        if (ex) v55 = asuint(fsub(1.0f, asfloat(v55))); // 003a70
        if (ex) v54 = asuint(fsub(asfloat(v54), asfloat(v57))); // 003a74
        m8 = ex && (abs(asfloat(v54))<asfloat(v56)); // 003a78
        if (ex) v56 = (m8 ? v55 : asuint(1.0f)); // 003a80
        ex = m0; // 003a88
        if (ex) v51 = asuint(fadd(asfloat(v51), asfloat(v53))); // 003a8c
        if (ex) v53 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 003a90
        if (ex) v50 = asuint(fadd(asfloat(v50), asfloat(v52))); // 003a94
        if (ex) v54 = asuint(mul_legacy(asfloat(v52), asfloat(v41))); // 003a98
        s8 = 0x1b6u; // 003a9c
        s9 = 0xc00000u; // 003aa0
        if (ex) v55 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v51))); // 003aa8
        s10 = reversebits(0x28u); // 003ab0
        if (ex) v52 = asuint(fmad(asfloat(v54), asfloat(v36), asfloat(v50))); // 003ab4
        s11 = asuint(0.0f); // 003abc
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v56))); // 003ac0
        if (ex) v56 = asuint(mul_legacy(asfloat(v47), asfloat(v41))); // 003ac4
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v52), asfloat(v55)), 0.0f); v57 = asuint(t.x); } // 003ac8
        if (ex) v52 = asuint(fadd(asfloat(v48), asfloat(v49))); // 003ad4
        if (ex) v55 = asuint(mul_legacy(asfloat(v49), asfloat(v41))); // 003ad8
        if (ex) v47 = asuint(fmad(asfloat(v55), asfloat(v36), asfloat(v52))); // 003adc
        m8 = ex && (0.0f>asfloat(v57)); // 003ae8
        if (ex) v49 = (0x7fffffffu & v57); // 003af0
        m0 = m2 || m8; scc = m0; // 003af8
        if (ex) v58 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 003afc
        m0 = ex; // 003b04
        if (ex) v48 = asuint(mul_legacy(asfloat(v58), asfloat(v45))); // 003b08
        if (ex) v48 = (m8 ? v40 : v48); // 003b0c
        ex = ex && (0xffffffffu==v43); // 003b14
        j_03b60 = j_03b60 || (!ex); live = !(!ex); // 003b18
    }
    if (live) {
        if (ex) v57 = asuint(fadd(asfloat(s51), 1.0f)); // 003b1c
        if (ex) v58 = (m8 ? v44 : v37); // 003b24
        m10 = ex; // 003b2c
        if (ex) v59 = asuint(fsub(asfloat(v57), asfloat(v49))); // 003b30
        if (ex) v60 = asuint(fsub(asfloat(v57), asfloat(v47))); // 003b34
        if (ex) v57 = asuint(1.0f); // 003b38
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 003b3c
        ex = ex && (asfloat(v60)<asfloat(v58)); // 003b40
        m8 = ex && (asfloat(v49)<asfloat(v47)); // 003b44
        if (ex) v47 = (m8 ? asuint(0.0f) : asuint(-1.0f)); // 003b4c
        if (ex) v57 = asuint(fmad(asfloat(v48), asfloat(v47), 1.0f)); // 003b54
        ex = m10; // 003b5c
    }
    live = live || j_03b60; // 003b60
    if (live) {
        ex = m0 && !ex; scc = ex; // 003b60
        if (ex) v47 = asuint(fmad(asfloat(v42), asfloat(v56), asfloat(v47))); // 003b64
        if (ex) v57 = asuint(mul_legacy(asfloat(v42), asfloat(v56))); // 003b68
        if (ex) v48 = asuint(fsub(1.0f, asfloat(v48))); // 003b6c
        if (ex) v47 = asuint(fsub(asfloat(v47), asfloat(v49))); // 003b70
        m8 = ex && (abs(asfloat(v47))<asfloat(v57)); // 003b74
        if (ex) v57 = (m8 ? v48 : asuint(1.0f)); // 003b7c
        ex = m0; // 003b84
        if (ex) v48 = asuint(fadd(asfloat(v50), asfloat(v54))); // 003b88
        if (ex) v47 = asuint(fadd(asfloat(v51), asfloat(v53))); // 003b8c
        if (ex) v49 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 003b90
        if (ex) v50 = asuint(mul_legacy(asfloat(v54), asfloat(v41))); // 003b94
        s8 = 0x1b6u; // 003b98
        s9 = 0xc00000u; // 003b9c
        s10 = reversebits(0x28u); // 003ba4
        if (ex) v53 = asuint(fmad(asfloat(v49), asfloat(v36), asfloat(v47))); // 003ba8
        if (ex) v51 = asuint(fmad(asfloat(v50), asfloat(v36), asfloat(v48))); // 003bb0
        s11 = asuint(0.0f); // 003bb8
        if (ex) v52 = asuint(fadd(asfloat(v52), asfloat(v55))); // 003bbc
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v51), asfloat(v53)), 0.0f); v54 = asuint(t.x); } // 003bc0
        if (ex) v53 = asuint(mul_legacy(asfloat(v55), asfloat(v41))); // 003bcc
        if (ex) v55 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v52))); // 003bd0
        m8 = ex && (0.0f>asfloat(v54)); // 003bdc
        m0 = m2 || m8; scc = m0; // 003be4
        if (ex) v51 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 003be8
        m0 = ex; // 003bf0
        if (ex) v58 = asuint(mul_legacy(asfloat(v51), asfloat(v45))); // 003bf4
        if (ex) v51 = asuint(mul_legacy(asfloat(v46), asfloat(v57))); // 003bf8
        if (ex) v46 = asuint(mul_legacy(asfloat(v56), asfloat(v41))); // 003bfc
        if (ex) v56 = (0x7fffffffu & v54); // 003c00
        if (ex) v54 = (m8 ? v40 : v58); // 003c08
        ex = ex && (0xffffffffu==v43); // 003c10
        j_03c5c = j_03c5c || (!ex); live = !(!ex); // 003c14
    }
    if (live) {
        if (ex) v57 = asuint(fadd(asfloat(s51), 1.0f)); // 003c18
        if (ex) v58 = (m8 ? v44 : v37); // 003c20
        m10 = ex; // 003c28
        if (ex) v59 = asuint(fsub(asfloat(v57), asfloat(v56))); // 003c2c
        if (ex) v60 = asuint(fsub(asfloat(v57), asfloat(v55))); // 003c30
        if (ex) v57 = asuint(1.0f); // 003c34
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 003c38
        ex = ex && (asfloat(v60)<asfloat(v58)); // 003c3c
        m8 = ex && (asfloat(v56)<asfloat(v55)); // 003c40
        if (ex) v55 = (m8 ? asuint(0.0f) : asuint(-1.0f)); // 003c48
        if (ex) v57 = asuint(fmad(asfloat(v54), asfloat(v55), 1.0f)); // 003c50
        ex = m10; // 003c58
    }
    live = live || j_03c5c; // 003c5c
    if (live) {
        ex = m0 && !ex; scc = ex; // 003c5c
        if (ex) v55 = asuint(fmad(asfloat(v42), asfloat(v46), asfloat(v55))); // 003c60
        if (ex) v57 = asuint(mul_legacy(asfloat(v42), asfloat(v46))); // 003c64
        if (ex) v54 = asuint(fsub(1.0f, asfloat(v54))); // 003c68
        if (ex) v55 = asuint(fsub(asfloat(v55), asfloat(v56))); // 003c6c
        m8 = ex && (abs(asfloat(v55))<asfloat(v57)); // 003c70
        if (ex) v57 = (m8 ? v54 : asuint(1.0f)); // 003c78
        ex = m0; // 003c80
        if (ex) v36 = asuint(mul_legacy(asfloat(v41), asfloat(v36))); // 003c84
        s8 = 0x1b6u; // 003c88
        s9 = 0xc00000u; // 003c8c
        s10 = reversebits(0x28u); // 003c94
        s11 = asuint(0.0f); // 003c98
        if (ex) v50 = asuint(fmad(asfloat(v36), asfloat(v50), asfloat(v50))); // 003c9c
        if (ex) v49 = asuint(fmad(asfloat(v36), asfloat(v49), asfloat(v49))); // 003ca0
        if (ex) v53 = asuint(fmad(asfloat(v36), asfloat(v53), asfloat(v53))); // 003ca4
        if (ex) v51 = asuint(mul_legacy(asfloat(v51), asfloat(v57))); // 003ca8
        if (ex) v48 = asuint(fadd(asfloat(v50), asfloat(v48))); // 003cac
        if (ex) v47 = asuint(fadd(asfloat(v49), asfloat(v47))); // 003cb0
        if (ex) v36 = asuint(fadd(asfloat(v53), asfloat(v52))); // 003cb4
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v48), asfloat(v47)), 0.0f); v47 = asuint(t.x); } // 003cb8
        m8 = ex && (0.0f>asfloat(v47)); // 003cc8
        if (ex) v47 = (0x7fffffffu & v47); // 003cd0
        m0 = m2 || m8; scc = m0; // 003cd8
        if (ex) v48 = (m0 ? asuint(1.0f) : asuint(0.0f)); // 003cdc
        m0 = ex; // 003ce4
        if (ex) v45 = asuint(mul_legacy(asfloat(v48), asfloat(v45))); // 003ce8
        if (ex) v40 = (m8 ? v40 : v45); // 003cec
        ex = ex && (0xffffffffu==v43); // 003cf4
        j_03d40 = j_03d40 || (!ex); live = !(!ex); // 003cf8
    }
    if (live) {
        if (ex) v43 = asuint(fadd(asfloat(s51), 1.0f)); // 003cfc
        if (ex) v37 = (m8 ? v44 : v37); // 003d04
        m8 = ex; // 003d0c
        if (ex) v44 = asuint(fsub(asfloat(v43), asfloat(v47))); // 003d10
        if (ex) v43 = asuint(fsub(asfloat(v43), asfloat(v36))); // 003d14
        if (ex) v44 = asuint(mul_legacy(asfloat(v37), asfloat(v44))); // 003d18
        if (ex) v37 = asuint(1.0f); // 003d1c
        ex = ex && (asfloat(v43)<asfloat(v44)); // 003d20
        m2 = ex && (asfloat(v47)<asfloat(v36)); // 003d24
        if (ex) v36 = (m2 ? asuint(0.0f) : asuint(-1.0f)); // 003d2c
        if (ex) v37 = asuint(fmad(asfloat(v40), asfloat(v36), 1.0f)); // 003d34
        ex = m8; // 003d3c
    }
    live = live || j_03d40; // 003d40
    if (live) {
        ex = m0 && !ex; scc = ex; // 003d40
        if (ex) v37 = asuint(mul_legacy(asfloat(v46), asfloat(v41))); // 003d44
        if (ex) v40 = asuint(fsub(1.0f, asfloat(v40))); // 003d48
        if (ex) v36 = asuint(fmad(asfloat(v42), asfloat(v37), asfloat(v36))); // 003d4c
        if (ex) v37 = asuint(mul_legacy(asfloat(v42), asfloat(v37))); // 003d50
        if (ex) v36 = asuint(fsub(asfloat(v36), asfloat(v47))); // 003d54
        m2 = ex && (abs(asfloat(v36))<asfloat(v37)); // 003d58
        if (ex) v37 = (m2 ? v40 : asuint(1.0f)); // 003d60
        ex = m0; // 003d68
        if (ex) v46 = asuint(mul_legacy(asfloat(v51), asfloat(v37))); // 003d6c
    }
    live = live || j_03d70; // 003d70
    if (live) {
        ex = m32 && !ex; scc = ex; // 003d70
        j_047c0 = j_047c0 || (!ex); live = !(!ex); // 003d74
    }
    if (live) {
        m0 = ex; // 003d78
        ex = ex && (0xffffffffu==v43); // 003d7c
        j_03dc0 = j_03dc0 || (!ex); live = !(!ex); // 003d80
    }
    if (live) {
        if (ex) v46 = asuint(fadd(asfloat(s51), 1.0f)); // 003d84
        if (ex) v59 = (vcc ? v44 : v37); // 003d8c
        m2 = ex; // 003d90
        if (ex) v60 = asuint(fsub(asfloat(v46), asfloat(v58))); // 003d94
        if (ex) v61 = asuint(fsub(asfloat(v46), asfloat(v56))); // 003d98
        if (ex) v46 = asuint(1.0f); // 003d9c
        if (ex) v59 = asuint(mul_legacy(asfloat(v59), asfloat(v60))); // 003da0
        ex = ex && (asfloat(v61)<asfloat(v59)); // 003da4
        vcc = ex && (asfloat(v58)<asfloat(v56)); // 003da8
        if (ex) v46 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 003dac
        if (ex) v46 = asuint(fmad(asfloat(v46), asfloat(v57), 1.0f)); // 003db4
        ex = m2; // 003dbc
    }
    live = live || j_03dc0; // 003dc0
    if (live) {
        ex = m0 && !ex; scc = ex; // 003dc0
        if (ex) v56 = asuint(fmad(asfloat(v42), asfloat(v49), asfloat(v56))); // 003dc4
        if (ex) v46 = asuint(mul_legacy(asfloat(v42), asfloat(v49))); // 003dc8
        if (ex) v57 = asuint(fsub(1.0f, asfloat(v57))); // 003dcc
        if (ex) v56 = asuint(fsub(asfloat(v56), asfloat(v58))); // 003dd0
        vcc = ex && (abs(asfloat(v56))<asfloat(v46)); // 003dd4
        if (ex) v46 = (vcc ? v57 : asuint(1.0f)); // 003ddc
        ex = m0; // 003de0
        if (ex) v54 = asuint(fadd(asfloat(v54), asfloat(v53))); // 003de4
        if (ex) v55 = asuint(fadd(asfloat(v55), asfloat(v52))); // 003de8
        if (ex) v56 = asuint(mul_legacy(asfloat(v52), asfloat(v41))); // 003dec
        if (ex) v53 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 003df0
        s8 = 0x1b6u; // 003df4
        s9 = 0xc00000u; // 003df8
        s10 = reversebits(0x28u); // 003e00
        if (ex) v57 = asuint(fmad(asfloat(v56), asfloat(v36), asfloat(v55))); // 003e04
        if (ex) v52 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v54))); // 003e0c
        s11 = asuint(0.0f); // 003e14
        if (ex) v49 = asuint(mul_legacy(asfloat(v49), asfloat(v41))); // 003e18
        m0 = ex; // 003e1c
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v52), asfloat(v57)), 0.0f); v58 = asuint(t.x); } // 003e20
        if (ex) v52 = asuint(fadd(asfloat(v51), asfloat(v50))); // 003e2c
        if (ex) v57 = asuint(mul_legacy(asfloat(v50), asfloat(v41))); // 003e30
        if (ex) v50 = asuint(fmad(asfloat(v57), asfloat(v36), asfloat(v52))); // 003e34
        vcc = ex && (0.0f>asfloat(v58)); // 003e40
        if (ex) v59 = (0x7fffffffu & v58); // 003e44
        if (ex) v51 = (vcc ? v40 : v45); // 003e4c
        ex = ex && (0xffffffffu==v43); // 003e50
        j_03e94 = j_03e94 || (!ex); live = !(!ex); // 003e54
    }
    if (live) {
        if (ex) v58 = asuint(fadd(asfloat(s51), 1.0f)); // 003e58
        if (ex) v60 = (vcc ? v44 : v37); // 003e60
        m2 = ex; // 003e64
        if (ex) v61 = asuint(fsub(asfloat(v58), asfloat(v59))); // 003e68
        if (ex) v62 = asuint(fsub(asfloat(v58), asfloat(v50))); // 003e6c
        if (ex) v58 = asuint(1.0f); // 003e70
        if (ex) v60 = asuint(mul_legacy(asfloat(v60), asfloat(v61))); // 003e74
        ex = ex && (asfloat(v62)<asfloat(v60)); // 003e78
        vcc = ex && (asfloat(v59)<asfloat(v50)); // 003e7c
        if (ex) v50 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 003e80
        if (ex) v58 = asuint(fmad(asfloat(v50), asfloat(v51), 1.0f)); // 003e88
        ex = m2; // 003e90
    }
    live = live || j_03e94; // 003e94
    if (live) {
        ex = m0 && !ex; scc = ex; // 003e94
        if (ex) v50 = asuint(fmad(asfloat(v42), asfloat(v49), asfloat(v50))); // 003e98
        if (ex) v58 = asuint(mul_legacy(asfloat(v42), asfloat(v49))); // 003e9c
        if (ex) v51 = asuint(fsub(1.0f, asfloat(v51))); // 003ea0
        if (ex) v50 = asuint(fsub(asfloat(v50), asfloat(v59))); // 003ea4
        vcc = ex && (abs(asfloat(v50))<asfloat(v58)); // 003ea8
        if (ex) v58 = (vcc ? v51 : asuint(1.0f)); // 003eb0
        ex = m0; // 003eb4
        if (ex) v50 = asuint(fadd(asfloat(v54), asfloat(v53))); // 003eb8
        if (ex) v54 = asuint(mul_legacy(asfloat(v53), asfloat(v41))); // 003ebc
        if (ex) v51 = asuint(fadd(asfloat(v55), asfloat(v56))); // 003ec0
        if (ex) v56 = asuint(mul_legacy(asfloat(v56), asfloat(v41))); // 003ec4
        s8 = 0x1b6u; // 003ec8
        s9 = 0xc00000u; // 003ecc
        if (ex) v53 = asuint(fmad(asfloat(v54), asfloat(v36), asfloat(v50))); // 003ed4
        s10 = reversebits(0x28u); // 003edc
        if (ex) v55 = asuint(fmad(asfloat(v56), asfloat(v36), asfloat(v51))); // 003ee0
        s11 = asuint(0.0f); // 003ee8
        if (ex) v52 = asuint(fadd(asfloat(v52), asfloat(v57))); // 003eec
        if (ex) v57 = asuint(mul_legacy(asfloat(v57), asfloat(v41))); // 003ef0
        m0 = ex; // 003ef4
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v53), asfloat(v55)), 0.0f); v55 = asuint(t.x); } // 003ef8
        if (ex) v53 = asuint(mul_legacy(asfloat(v58), asfloat(v46))); // 003f04
        if (ex) v58 = asuint(mul_legacy(asfloat(v49), asfloat(v41))); // 003f08
        if (ex) v46 = asuint(fmad(asfloat(v57), asfloat(v36), asfloat(v52))); // 003f0c
        vcc = ex && (0.0f>asfloat(v55)); // 003f18
        if (ex) v55 = (0x7fffffffu & v55); // 003f1c
        if (ex) v49 = (vcc ? v40 : v45); // 003f24
        ex = ex && (0xffffffffu==v43); // 003f28
        j_03f6c = j_03f6c || (!ex); live = !(!ex); // 003f2c
    }
    if (live) {
        if (ex) v59 = asuint(fadd(asfloat(s51), 1.0f)); // 003f30
        if (ex) v60 = (vcc ? v44 : v37); // 003f38
        m2 = ex; // 003f3c
        if (ex) v61 = asuint(fsub(asfloat(v59), asfloat(v55))); // 003f40
        if (ex) v62 = asuint(fsub(asfloat(v59), asfloat(v46))); // 003f44
        if (ex) v59 = asuint(1.0f); // 003f48
        if (ex) v60 = asuint(mul_legacy(asfloat(v60), asfloat(v61))); // 003f4c
        ex = ex && (asfloat(v62)<asfloat(v60)); // 003f50
        vcc = ex && (asfloat(v55)<asfloat(v46)); // 003f54
        if (ex) v46 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 003f58
        if (ex) v59 = asuint(fmad(asfloat(v46), asfloat(v49), 1.0f)); // 003f60
        ex = m2; // 003f68
    }
    live = live || j_03f6c; // 003f6c
    if (live) {
        ex = m0 && !ex; scc = ex; // 003f6c
        if (ex) v46 = asuint(fmad(asfloat(v42), asfloat(v58), asfloat(v46))); // 003f70
        if (ex) v59 = asuint(mul_legacy(asfloat(v42), asfloat(v58))); // 003f74
        if (ex) v49 = asuint(fsub(1.0f, asfloat(v49))); // 003f78
        if (ex) v46 = asuint(fsub(asfloat(v46), asfloat(v55))); // 003f7c
        vcc = ex && (abs(asfloat(v46))<asfloat(v59)); // 003f80
        if (ex) v59 = (vcc ? v49 : asuint(1.0f)); // 003f88
        ex = m0; // 003f8c
        if (ex) v46 = asuint(fadd(asfloat(v50), asfloat(v54))); // 003f90
        if (ex) v55 = asuint(fadd(asfloat(v51), asfloat(v56))); // 003f94
        if (ex) v49 = asuint(mul_legacy(asfloat(v54), asfloat(v41))); // 003f98
        if (ex) v50 = asuint(mul_legacy(asfloat(v56), asfloat(v41))); // 003f9c
        s8 = 0x1b6u; // 003fa0
        s9 = 0xc00000u; // 003fa4
        s10 = reversebits(0x28u); // 003fac
        if (ex) v51 = asuint(fmad(asfloat(v49), asfloat(v36), asfloat(v46))); // 003fb0
        if (ex) v54 = asuint(fmad(asfloat(v50), asfloat(v36), asfloat(v55))); // 003fb8
        s11 = asuint(0.0f); // 003fc0
        if (ex) v56 = asuint(mul_legacy(asfloat(v53), asfloat(v59))); // 003fc4
        if (ex) v53 = asuint(mul_legacy(asfloat(v58), asfloat(v41))); // 003fc8
        m0 = ex; // 003fcc
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v51), asfloat(v54)), 0.0f); v60 = asuint(t.x); } // 003fd0
        if (ex) v51 = asuint(fadd(asfloat(v52), asfloat(v57))); // 003fdc
        if (ex) v52 = asuint(mul_legacy(asfloat(v57), asfloat(v41))); // 003fe0
        if (ex) v54 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v51))); // 003fe4
        vcc = ex && (0.0f>asfloat(v60)); // 003ff0
        if (ex) v59 = (0x7fffffffu & v60); // 003ff4
        if (ex) v58 = (vcc ? v40 : v45); // 003ffc
        ex = ex && (0xffffffffu==v43); // 004000
        j_04044 = j_04044 || (!ex); live = !(!ex); // 004004
    }
    if (live) {
        if (ex) v57 = asuint(fadd(asfloat(s51), 1.0f)); // 004008
        if (ex) v60 = (vcc ? v44 : v37); // 004010
        m2 = ex; // 004014
        if (ex) v61 = asuint(fsub(asfloat(v57), asfloat(v59))); // 004018
        if (ex) v62 = asuint(fsub(asfloat(v57), asfloat(v54))); // 00401c
        if (ex) v57 = asuint(1.0f); // 004020
        if (ex) v60 = asuint(mul_legacy(asfloat(v60), asfloat(v61))); // 004024
        ex = ex && (asfloat(v62)<asfloat(v60)); // 004028
        vcc = ex && (asfloat(v59)<asfloat(v54)); // 00402c
        if (ex) v54 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 004030
        if (ex) v57 = asuint(fmad(asfloat(v54), asfloat(v58), 1.0f)); // 004038
        ex = m2; // 004040
    }
    live = live || j_04044; // 004044
    if (live) {
        ex = m0 && !ex; scc = ex; // 004044
        if (ex) v54 = asuint(fmad(asfloat(v42), asfloat(v53), asfloat(v54))); // 004048
        if (ex) v57 = asuint(mul_legacy(asfloat(v42), asfloat(v53))); // 00404c
        if (ex) v58 = asuint(fsub(1.0f, asfloat(v58))); // 004050
        if (ex) v54 = asuint(fsub(asfloat(v54), asfloat(v59))); // 004054
        vcc = ex && (abs(asfloat(v54))<asfloat(v57)); // 004058
        if (ex) v57 = (vcc ? v58 : asuint(1.0f)); // 004060
        ex = m0; // 004064
        if (ex) v54 = asuint(fadd(asfloat(v46), asfloat(v49))); // 004070
        if (ex) v55 = asuint(fadd(asfloat(v55), asfloat(v50))); // 004074
        s8 = 0x1b6u; // 004078
        s9 = 0xc00000u; // 00407c
        s10 = reversebits(0x28u); // 004084
        if (ex) v46 = asuint(fsub(asfloat(v47), asfloat(v54))); // 004088
        if (ex) v47 = asuint(fsub(asfloat(v48), asfloat(v55))); // 00408c
        s11 = asuint(0.0f); // 004090
        if (ex) v46 = asuint(fmad(asfloat(v46), asfloat(v36), asfloat(v54))); // 004094
        if (ex) v47 = asuint(fmad(asfloat(v47), asfloat(v36), asfloat(v55))); // 00409c
        if (ex) { float4 t = tex(e_0_540).SampleLevel(samp_4, float2(asfloat(v46), asfloat(v47)), 0.0f); v46 = asuint(t.x); } // 0040a8
        vcc = ex && (0.0f>asfloat(v46)); // 0040b8
        if (ex) v46 = asuint(mul_legacy(asfloat(v56), asfloat(v57))); // 0040bc
        if (vcc) { uint _wf = (path_id << 2u) | (gi >> 6u); if (WaveActiveAllEqual(_wf)) { if (WaveIsFirstLane()) wave_flags[_wf] = 1u; } else { wave_flags[_wf] = 1u; } } // 0040c0
    }
    GroupMemoryBarrierWithGroupSync(); // 0040c0 unified 4-path Wave64-exact depth-march ballot
    if (live) {
        scc = wave_flags[(path_id << 2u) | (gi >> 6u)] != 0u; // 0040c0
        j_047c0 = j_047c0 || (!scc); live = !(!scc); // 0040c4
    }
    if (live) {
        if (ex) v56 = asuint(fmul(asfloat(v41), asfloat(v50))); // 0040c8
        if (ex) v57 = asuint(fmul(asfloat(v41), asfloat(v49))); // 0040cc
        if (ex) v50 = asuint(fadd(asfloat(v51), asfloat(v52))); // 0040d0
        if (ex) v51 = asuint(fmul(asfloat(v41), asfloat(v52))); // 0040d4
        m0 = ex; // 0040d8
        if (ex) v48 = asuint(fmad(asfloat(v56), asfloat(v36), asfloat(v55))); // 0040dc
        if (ex) v47 = asuint(fmad(asfloat(v57), asfloat(v36), asfloat(v54))); // 0040e4
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v47), asfloat(v48)), 0.0f); v49 = asuint(t.x); } // 0040ec
        if (ex) v48 = asuint(fmad(asfloat(v51), asfloat(v36), asfloat(v50))); // 0040f8
        vcc = ex && (0.0f>asfloat(v49)); // 004104
        if (ex) v52 = (0x7fffffffu & v49); // 004108
        if (ex) v47 = (vcc ? asuint(1.0f) : asuint(0.0f)); // 004110
        if (ex) v58 = asuint(mul_legacy(asfloat(v47), asfloat(v45))); // 004118
        if (ex) v47 = asuint(fmul(asfloat(v41), asfloat(v53))); // 00411c
        if (ex) v49 = (vcc ? v40 : v58); // 004120
        ex = ex && (0xffffffffu==v43); // 004124
        j_04168 = j_04168 || (!ex); live = !(!ex); // 004128
    }
    if (live) {
        if (ex) v53 = asuint(fadd(asfloat(s51), 1.0f)); // 00412c
        if (ex) v58 = (vcc ? v44 : v37); // 004134
        m2 = ex; // 004138
        if (ex) v59 = asuint(fsub(asfloat(v53), asfloat(v52))); // 00413c
        if (ex) v53 = asuint(fsub(asfloat(v53), asfloat(v48))); // 004140
        if (ex) v59 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 004144
        if (ex) v58 = asuint(1.0f); // 004148
        ex = ex && (asfloat(v53)<asfloat(v59)); // 00414c
        vcc = ex && (asfloat(v52)<asfloat(v48)); // 004150
        if (ex) v48 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 004154
        if (ex) v58 = asuint(fmad(asfloat(v49), asfloat(v48), 1.0f)); // 00415c
        ex = m2; // 004164
    }
    live = live || j_04168; // 004168
    if (live) {
        ex = m0 && !ex; scc = ex; // 004168
        if (ex) v48 = asuint(fmad(asfloat(v47), asfloat(v42), asfloat(v48))); // 00416c
        if (ex) v53 = asuint(mul_legacy(asfloat(v47), asfloat(v42))); // 004170
        if (ex) v49 = asuint(fsub(1.0f, asfloat(v49))); // 004174
        if (ex) v48 = asuint(fsub(asfloat(v48), asfloat(v52))); // 004178
        vcc = ex && (abs(asfloat(v48))<asfloat(v53)); // 00417c
        if (ex) v58 = (vcc ? v49 : asuint(1.0f)); // 004184
        ex = m0; // 004188
        if (ex) v48 = asuint(fadd(asfloat(v54), asfloat(v57))); // 00418c
        if (ex) v53 = asuint(fmul(asfloat(v41), asfloat(v57))); // 004190
        if (ex) v49 = asuint(fadd(asfloat(v55), asfloat(v56))); // 004194
        if (ex) v52 = asuint(fmul(asfloat(v41), asfloat(v56))); // 004198
        s8 = 0x1b6u; // 00419c
        s9 = 0xc00000u; // 0041a0
        if (ex) v54 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v48))); // 0041a8
        s10 = reversebits(0x28u); // 0041b0
        if (ex) v55 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v49))); // 0041b4
        s11 = asuint(0.0f); // 0041bc
        if (ex) v50 = asuint(fadd(asfloat(v50), asfloat(v51))); // 0041c0
        if (ex) v51 = asuint(fmul(asfloat(v41), asfloat(v51))); // 0041c4
        if (ex) v46 = asuint(mul_legacy(asfloat(v58), asfloat(v46))); // 0041c8
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v54), asfloat(v55)), 0.0f); v54 = asuint(t.x); } // 0041cc
        if (ex) v47 = asuint(fmul(asfloat(v41), asfloat(v47))); // 0041d8
        m0 = ex; // 0041dc
        vcc = ex && (0.0f>asfloat(v54)); // 0041e4
        if (ex) v57 = (0x7fffffffu & v54); // 0041e8
        if (ex) v55 = (vcc ? asuint(1.0f) : asuint(0.0f)); // 0041f0
        if (ex) v56 = asuint(mul_legacy(asfloat(v55), asfloat(v45))); // 0041f8
        if (ex) v55 = asuint(fmad(asfloat(v51), asfloat(v36), asfloat(v50))); // 0041fc
        if (ex) v56 = (vcc ? v40 : v56); // 004204
        ex = ex && (0xffffffffu==v43); // 004208
        j_0424c = j_0424c || (!ex); live = !(!ex); // 00420c
    }
    if (live) {
        if (ex) v54 = asuint(fadd(asfloat(s51), 1.0f)); // 004210
        if (ex) v58 = (vcc ? v44 : v37); // 004218
        m2 = ex; // 00421c
        if (ex) v59 = asuint(fsub(asfloat(v54), asfloat(v57))); // 004220
        if (ex) v60 = asuint(fsub(asfloat(v54), asfloat(v55))); // 004224
        if (ex) v54 = asuint(1.0f); // 004228
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 00422c
        ex = ex && (asfloat(v60)<asfloat(v58)); // 004230
        vcc = ex && (asfloat(v57)<asfloat(v55)); // 004234
        if (ex) v54 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 004238
        if (ex) v54 = asuint(fmad(asfloat(v56), asfloat(v54), 1.0f)); // 004240
        ex = m2; // 004248
    }
    live = live || j_0424c; // 00424c
    if (live) {
        ex = m0 && !ex; scc = ex; // 00424c
        if (ex) v55 = asuint(fmad(asfloat(v47), asfloat(v42), asfloat(v55))); // 004250
        if (ex) v54 = asuint(mul_legacy(asfloat(v47), asfloat(v42))); // 004254
        if (ex) v56 = asuint(fsub(1.0f, asfloat(v56))); // 004258
        if (ex) v55 = asuint(fsub(asfloat(v55), asfloat(v57))); // 00425c
        vcc = ex && (abs(asfloat(v55))<asfloat(v54)); // 004260
        if (ex) v54 = (vcc ? v56 : asuint(1.0f)); // 004268
        ex = m0; // 00426c
        if (ex) v48 = asuint(fadd(asfloat(v48), asfloat(v53))); // 004270
        if (ex) v49 = asuint(fadd(asfloat(v49), asfloat(v52))); // 004274
        if (ex) v53 = asuint(fmul(asfloat(v41), asfloat(v53))); // 004278
        if (ex) v52 = asuint(fmul(asfloat(v41), asfloat(v52))); // 00427c
        s8 = 0x1b6u; // 004280
        s9 = 0xc00000u; // 004284
        s10 = reversebits(0x28u); // 00428c
        if (ex) v55 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v48))); // 004290
        if (ex) v56 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v49))); // 004298
        s11 = asuint(0.0f); // 0042a0
        if (ex) v50 = asuint(fadd(asfloat(v50), asfloat(v51))); // 0042a4
        if (ex) v51 = asuint(fmul(asfloat(v41), asfloat(v51))); // 0042a8
        if (ex) v46 = asuint(mul_legacy(asfloat(v54), asfloat(v46))); // 0042ac
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v55), asfloat(v56)), 0.0f); v55 = asuint(t.x); } // 0042b0
        if (ex) v47 = asuint(fmul(asfloat(v41), asfloat(v47))); // 0042bc
        m0 = ex; // 0042c0
        vcc = ex && (0.0f>asfloat(v55)); // 0042c8
        if (ex) v57 = (0x7fffffffu & v55); // 0042cc
        if (ex) v56 = (vcc ? asuint(1.0f) : asuint(0.0f)); // 0042d4
        if (ex) v58 = asuint(mul_legacy(asfloat(v56), asfloat(v45))); // 0042dc
        if (ex) v56 = asuint(fmad(asfloat(v51), asfloat(v36), asfloat(v50))); // 0042e0
        if (ex) v55 = (vcc ? v40 : v58); // 0042e8
        ex = ex && (0xffffffffu==v43); // 0042ec
        j_04330 = j_04330 || (!ex); live = !(!ex); // 0042f0
    }
    if (live) {
        if (ex) v54 = asuint(fadd(asfloat(s51), 1.0f)); // 0042f4
        if (ex) v58 = (vcc ? v44 : v37); // 0042fc
        m2 = ex; // 004300
        if (ex) v59 = asuint(fsub(asfloat(v54), asfloat(v57))); // 004304
        if (ex) v60 = asuint(fsub(asfloat(v54), asfloat(v56))); // 004308
        if (ex) v54 = asuint(1.0f); // 00430c
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 004310
        ex = ex && (asfloat(v60)<asfloat(v58)); // 004314
        vcc = ex && (asfloat(v57)<asfloat(v56)); // 004318
        if (ex) v54 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 00431c
        if (ex) v54 = asuint(fmad(asfloat(v55), asfloat(v54), 1.0f)); // 004324
        ex = m2; // 00432c
    }
    live = live || j_04330; // 004330
    if (live) {
        ex = m0 && !ex; scc = ex; // 004330
        if (ex) v56 = asuint(fmad(asfloat(v47), asfloat(v42), asfloat(v56))); // 004334
        if (ex) v54 = asuint(mul_legacy(asfloat(v47), asfloat(v42))); // 004338
        if (ex) v55 = asuint(fsub(1.0f, asfloat(v55))); // 00433c
        if (ex) v56 = asuint(fsub(asfloat(v56), asfloat(v57))); // 004340
        vcc = ex && (abs(asfloat(v56))<asfloat(v54)); // 004344
        if (ex) v54 = (vcc ? v55 : asuint(1.0f)); // 00434c
        ex = m0; // 004350
        if (ex) v48 = asuint(fadd(asfloat(v48), asfloat(v53))); // 004354
        if (ex) v49 = asuint(fadd(asfloat(v49), asfloat(v52))); // 004358
        if (ex) v53 = asuint(fmul(asfloat(v41), asfloat(v53))); // 00435c
        if (ex) v52 = asuint(fmul(asfloat(v41), asfloat(v52))); // 004360
        s8 = 0x1b6u; // 004364
        s9 = 0xc00000u; // 004368
        s10 = reversebits(0x28u); // 004370
        if (ex) v55 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v48))); // 004374
        if (ex) v56 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v49))); // 00437c
        s11 = asuint(0.0f); // 004384
        if (ex) v50 = asuint(fadd(asfloat(v50), asfloat(v51))); // 004388
        if (ex) v51 = asuint(fmul(asfloat(v41), asfloat(v51))); // 00438c
        if (ex) v46 = asuint(mul_legacy(asfloat(v54), asfloat(v46))); // 004390
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v55), asfloat(v56)), 0.0f); v56 = asuint(t.x); } // 004394
        if (ex) v47 = asuint(fmul(asfloat(v41), asfloat(v47))); // 0043a0
        m0 = ex; // 0043a4
        vcc = ex && (0.0f>asfloat(v56)); // 0043ac
        if (ex) v57 = (0x7fffffffu & v56); // 0043b0
        if (ex) v55 = (vcc ? asuint(1.0f) : asuint(0.0f)); // 0043b8
        if (ex) v58 = asuint(mul_legacy(asfloat(v55), asfloat(v45))); // 0043c0
        if (ex) v55 = asuint(fmad(asfloat(v51), asfloat(v36), asfloat(v50))); // 0043c4
        if (ex) v56 = (vcc ? v40 : v58); // 0043cc
        ex = ex && (0xffffffffu==v43); // 0043d0
        j_04414 = j_04414 || (!ex); live = !(!ex); // 0043d4
    }
    if (live) {
        if (ex) v54 = asuint(fadd(asfloat(s51), 1.0f)); // 0043d8
        if (ex) v58 = (vcc ? v44 : v37); // 0043e0
        m2 = ex; // 0043e4
        if (ex) v59 = asuint(fsub(asfloat(v54), asfloat(v57))); // 0043e8
        if (ex) v60 = asuint(fsub(asfloat(v54), asfloat(v55))); // 0043ec
        if (ex) v54 = asuint(1.0f); // 0043f0
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 0043f4
        ex = ex && (asfloat(v60)<asfloat(v58)); // 0043f8
        vcc = ex && (asfloat(v57)<asfloat(v55)); // 0043fc
        if (ex) v54 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 004400
        if (ex) v54 = asuint(fmad(asfloat(v56), asfloat(v54), 1.0f)); // 004408
        ex = m2; // 004410
    }
    live = live || j_04414; // 004414
    if (live) {
        ex = m0 && !ex; scc = ex; // 004414
        if (ex) v55 = asuint(fmad(asfloat(v47), asfloat(v42), asfloat(v55))); // 004418
        if (ex) v54 = asuint(mul_legacy(asfloat(v47), asfloat(v42))); // 00441c
        if (ex) v56 = asuint(fsub(1.0f, asfloat(v56))); // 004420
        if (ex) v55 = asuint(fsub(asfloat(v55), asfloat(v57))); // 004424
        vcc = ex && (abs(asfloat(v55))<asfloat(v54)); // 004428
        if (ex) v54 = (vcc ? v56 : asuint(1.0f)); // 004430
        ex = m0; // 004434
        if (ex) v48 = asuint(fadd(asfloat(v48), asfloat(v53))); // 004438
        if (ex) v49 = asuint(fadd(asfloat(v49), asfloat(v52))); // 00443c
        if (ex) v53 = asuint(fmul(asfloat(v41), asfloat(v53))); // 004440
        if (ex) v52 = asuint(fmul(asfloat(v41), asfloat(v52))); // 004444
        s8 = 0x1b6u; // 004448
        s9 = 0xc00000u; // 00444c
        s10 = reversebits(0x28u); // 004454
        if (ex) v55 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v48))); // 004458
        if (ex) v56 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v49))); // 004460
        s11 = asuint(0.0f); // 004468
        if (ex) v50 = asuint(fadd(asfloat(v50), asfloat(v51))); // 00446c
        if (ex) v51 = asuint(fmul(asfloat(v41), asfloat(v51))); // 004470
        if (ex) v46 = asuint(mul_legacy(asfloat(v54), asfloat(v46))); // 004474
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v55), asfloat(v56)), 0.0f); v56 = asuint(t.x); } // 004478
        if (ex) v47 = asuint(fmul(asfloat(v41), asfloat(v47))); // 004484
        m0 = ex; // 004488
        vcc = ex && (0.0f>asfloat(v56)); // 004490
        if (ex) v57 = (0x7fffffffu & v56); // 004494
        if (ex) v55 = (vcc ? asuint(1.0f) : asuint(0.0f)); // 00449c
        if (ex) v58 = asuint(mul_legacy(asfloat(v55), asfloat(v45))); // 0044a4
        if (ex) v55 = asuint(fmad(asfloat(v51), asfloat(v36), asfloat(v50))); // 0044a8
        if (ex) v56 = (vcc ? v40 : v58); // 0044b0
        ex = ex && (0xffffffffu==v43); // 0044b4
        j_044f8 = j_044f8 || (!ex); live = !(!ex); // 0044b8
    }
    if (live) {
        if (ex) v54 = asuint(fadd(asfloat(s51), 1.0f)); // 0044bc
        if (ex) v58 = (vcc ? v44 : v37); // 0044c4
        m2 = ex; // 0044c8
        if (ex) v59 = asuint(fsub(asfloat(v54), asfloat(v57))); // 0044cc
        if (ex) v60 = asuint(fsub(asfloat(v54), asfloat(v55))); // 0044d0
        if (ex) v54 = asuint(1.0f); // 0044d4
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 0044d8
        ex = ex && (asfloat(v60)<asfloat(v58)); // 0044dc
        vcc = ex && (asfloat(v57)<asfloat(v55)); // 0044e0
        if (ex) v54 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 0044e4
        if (ex) v54 = asuint(fmad(asfloat(v56), asfloat(v54), 1.0f)); // 0044ec
        ex = m2; // 0044f4
    }
    live = live || j_044f8; // 0044f8
    if (live) {
        ex = m0 && !ex; scc = ex; // 0044f8
        if (ex) v55 = asuint(fmad(asfloat(v47), asfloat(v42), asfloat(v55))); // 0044fc
        if (ex) v54 = asuint(mul_legacy(asfloat(v47), asfloat(v42))); // 004500
        if (ex) v56 = asuint(fsub(1.0f, asfloat(v56))); // 004504
        if (ex) v55 = asuint(fsub(asfloat(v55), asfloat(v57))); // 004508
        vcc = ex && (abs(asfloat(v55))<asfloat(v54)); // 00450c
        if (ex) v54 = (vcc ? v56 : asuint(1.0f)); // 004514
        ex = m0; // 004518
        if (ex) v48 = asuint(fadd(asfloat(v48), asfloat(v53))); // 00451c
        if (ex) v49 = asuint(fadd(asfloat(v49), asfloat(v52))); // 004520
        if (ex) v53 = asuint(fmul(asfloat(v41), asfloat(v53))); // 004524
        if (ex) v52 = asuint(fmul(asfloat(v41), asfloat(v52))); // 004528
        s8 = 0x1b6u; // 00452c
        s9 = 0xc00000u; // 004530
        s10 = reversebits(0x28u); // 004538
        if (ex) v55 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v48))); // 00453c
        if (ex) v56 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v49))); // 004544
        s11 = asuint(0.0f); // 00454c
        if (ex) v50 = asuint(fadd(asfloat(v50), asfloat(v51))); // 004550
        if (ex) v51 = asuint(fmul(asfloat(v41), asfloat(v51))); // 004554
        if (ex) v46 = asuint(mul_legacy(asfloat(v54), asfloat(v46))); // 004558
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v55), asfloat(v56)), 0.0f); v55 = asuint(t.x); } // 00455c
        if (ex) v47 = asuint(fmul(asfloat(v41), asfloat(v47))); // 004568
        m0 = ex; // 00456c
        vcc = ex && (0.0f>asfloat(v55)); // 004574
        if (ex) v57 = (0x7fffffffu & v55); // 004578
        if (ex) v56 = (vcc ? asuint(1.0f) : asuint(0.0f)); // 004580
        if (ex) v58 = asuint(mul_legacy(asfloat(v56), asfloat(v45))); // 004588
        if (ex) v56 = asuint(fmad(asfloat(v51), asfloat(v36), asfloat(v50))); // 00458c
        if (ex) v54 = (vcc ? v40 : v58); // 004594
        ex = ex && (0xffffffffu==v43); // 004598
        j_045dc = j_045dc || (!ex); live = !(!ex); // 00459c
    }
    if (live) {
        if (ex) v55 = asuint(fadd(asfloat(s51), 1.0f)); // 0045a0
        if (ex) v58 = (vcc ? v44 : v37); // 0045a8
        m2 = ex; // 0045ac
        if (ex) v59 = asuint(fsub(asfloat(v55), asfloat(v57))); // 0045b0
        if (ex) v60 = asuint(fsub(asfloat(v55), asfloat(v56))); // 0045b4
        if (ex) v55 = asuint(1.0f); // 0045b8
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 0045bc
        ex = ex && (asfloat(v60)<asfloat(v58)); // 0045c0
        vcc = ex && (asfloat(v57)<asfloat(v56)); // 0045c4
        if (ex) v55 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 0045c8
        if (ex) v55 = asuint(fmad(asfloat(v54), asfloat(v55), 1.0f)); // 0045d0
        ex = m2; // 0045d8
    }
    live = live || j_045dc; // 0045dc
    if (live) {
        ex = m0 && !ex; scc = ex; // 0045dc
        if (ex) v56 = asuint(fmad(asfloat(v47), asfloat(v42), asfloat(v56))); // 0045e0
        if (ex) v55 = asuint(mul_legacy(asfloat(v47), asfloat(v42))); // 0045e4
        if (ex) v54 = asuint(fsub(1.0f, asfloat(v54))); // 0045e8
        if (ex) v56 = asuint(fsub(asfloat(v56), asfloat(v57))); // 0045ec
        vcc = ex && (abs(asfloat(v56))<asfloat(v55)); // 0045f0
        if (ex) v55 = (vcc ? v54 : asuint(1.0f)); // 0045f8
        ex = m0; // 0045fc
        if (ex) v54 = asuint(fadd(asfloat(v48), asfloat(v53))); // 004600
        if (ex) v49 = asuint(fadd(asfloat(v49), asfloat(v52))); // 004604
        if (ex) v53 = asuint(fmul(asfloat(v41), asfloat(v53))); // 004608
        if (ex) v52 = asuint(fmul(asfloat(v41), asfloat(v52))); // 00460c
        s8 = 0x1b6u; // 004610
        s9 = 0xc00000u; // 004614
        s10 = reversebits(0x28u); // 00461c
        if (ex) v48 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v54))); // 004620
        if (ex) v56 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v49))); // 004628
        s11 = asuint(0.0f); // 004630
        if (ex) v50 = asuint(fadd(asfloat(v50), asfloat(v51))); // 004634
        if (ex) v51 = asuint(fmul(asfloat(v41), asfloat(v51))); // 004638
        m0 = ex; // 00463c
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v48), asfloat(v56)), 0.0f); v56 = asuint(t.x); } // 004640
        vcc = ex && (0.0f>asfloat(v56)); // 004650
        if (ex) v57 = (0x7fffffffu & v56); // 004654
        if (ex) v48 = (vcc ? asuint(1.0f) : asuint(0.0f)); // 00465c
        if (ex) v58 = asuint(mul_legacy(asfloat(v48), asfloat(v45))); // 004664
        if (ex) v48 = asuint(mul_legacy(asfloat(v55), asfloat(v46))); // 004668
        if (ex) v46 = asuint(fmul(asfloat(v41), asfloat(v47))); // 00466c
        if (ex) v47 = asuint(fmad(asfloat(v51), asfloat(v36), asfloat(v50))); // 004670
        if (ex) v56 = (vcc ? v40 : v58); // 004678
        ex = ex && (0xffffffffu==v43); // 00467c
        j_046c0 = j_046c0 || (!ex); live = !(!ex); // 004680
    }
    if (live) {
        if (ex) v55 = asuint(fadd(asfloat(s51), 1.0f)); // 004684
        if (ex) v58 = (vcc ? v44 : v37); // 00468c
        m2 = ex; // 004690
        if (ex) v59 = asuint(fsub(asfloat(v55), asfloat(v57))); // 004694
        if (ex) v60 = asuint(fsub(asfloat(v55), asfloat(v47))); // 004698
        if (ex) v55 = asuint(1.0f); // 00469c
        if (ex) v58 = asuint(mul_legacy(asfloat(v58), asfloat(v59))); // 0046a0
        ex = ex && (asfloat(v60)<asfloat(v58)); // 0046a4
        vcc = ex && (asfloat(v57)<asfloat(v47)); // 0046a8
        if (ex) v47 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 0046ac
        if (ex) v55 = asuint(fmad(asfloat(v56), asfloat(v47), 1.0f)); // 0046b4
        ex = m2; // 0046bc
    }
    live = live || j_046c0; // 0046c0
    if (live) {
        ex = m0 && !ex; scc = ex; // 0046c0
        if (ex) v47 = asuint(fmad(asfloat(v46), asfloat(v42), asfloat(v47))); // 0046c4
        if (ex) v55 = asuint(mul_legacy(asfloat(v46), asfloat(v42))); // 0046c8
        if (ex) v56 = asuint(fsub(1.0f, asfloat(v56))); // 0046cc
        if (ex) v47 = asuint(fsub(asfloat(v47), asfloat(v57))); // 0046d0
        vcc = ex && (abs(asfloat(v47))<asfloat(v55)); // 0046d4
        if (ex) v55 = (vcc ? v56 : asuint(1.0f)); // 0046dc
        ex = m0; // 0046e0
        if (ex) v47 = asuint(fadd(asfloat(v54), asfloat(v53))); // 0046e4
        if (ex) v49 = asuint(fadd(asfloat(v49), asfloat(v52))); // 0046e8
        if (ex) v53 = asuint(fmul(asfloat(v41), asfloat(v53))); // 0046ec
        if (ex) v52 = asuint(fmul(asfloat(v41), asfloat(v52))); // 0046f0
        s8 = 0x1b6u; // 0046f4
        s9 = 0xc00000u; // 0046f8
        s10 = reversebits(0x28u); // 004700
        if (ex) v47 = asuint(fmad(asfloat(v53), asfloat(v36), asfloat(v47))); // 004704
        if (ex) v49 = asuint(fmad(asfloat(v52), asfloat(v36), asfloat(v49))); // 004708
        s11 = asuint(0.0f); // 00470c
        m0 = ex; // 004710
        if (ex) { float4 t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v47), asfloat(v49)), 0.0f); v49 = asuint(t.x); } // 004714
        if (ex) v47 = asuint(fadd(asfloat(v50), asfloat(v51))); // 004720
        if (ex) v50 = asuint(fmul(asfloat(v41), asfloat(v51))); // 004724
        if (ex) v47 = asuint(fmad(asfloat(v50), asfloat(v36), asfloat(v47))); // 004728
        vcc = ex && (0.0f>asfloat(v49)); // 004730
        if (ex) v52 = (vcc ? asuint(1.0f) : asuint(0.0f)); // 004734
        if (ex) v51 = asuint(mul_legacy(asfloat(v52), asfloat(v45))); // 00473c
        if (ex) v45 = asuint(mul_legacy(asfloat(v55), asfloat(v48))); // 004740
        if (ex) v48 = (0x7fffffffu & v49); // 004744
        if (ex) v36 = (vcc ? v40 : v51); // 00474c
        ex = ex && (0xffffffffu==v43); // 004750
        j_04794 = j_04794 || (!ex); live = !(!ex); // 004754
    }
    if (live) {
        if (ex) v40 = asuint(fadd(asfloat(s51), 1.0f)); // 004758
        if (ex) v37 = (vcc ? v44 : v37); // 004760
        m2 = ex; // 004764
        if (ex) v41 = asuint(fsub(asfloat(v40), asfloat(v48))); // 004768
        if (ex) v40 = asuint(fsub(asfloat(v40), asfloat(v47))); // 00476c
        if (ex) v41 = asuint(mul_legacy(asfloat(v37), asfloat(v41))); // 004770
        if (ex) v37 = asuint(1.0f); // 004774
        ex = ex && (asfloat(v40)<asfloat(v41)); // 004778
        vcc = ex && (asfloat(v48)<asfloat(v47)); // 00477c
        if (ex) v37 = (vcc ? asuint(0.0f) : asuint(-1.0f)); // 004780
        if (ex) v37 = asuint(fmad(asfloat(v36), asfloat(v37), 1.0f)); // 004788
        ex = m2; // 004790
    }
    live = live || j_04794; // 004794
    if (live) {
        ex = m0 && !ex; scc = ex; // 004794
        if (ex) v37 = asuint(fmul(asfloat(v41), asfloat(v46))); // 004798
        if (ex) v36 = asuint(fsub(1.0f, asfloat(v36))); // 00479c
        if (ex) v47 = asuint(fmad(asfloat(v37), asfloat(v42), asfloat(v47))); // 0047a0
        if (ex) v37 = asuint(mul_legacy(asfloat(v37), asfloat(v42))); // 0047a4
        if (ex) v40 = asuint(fsub(asfloat(v47), asfloat(v48))); // 0047a8
        vcc = ex && (abs(asfloat(v40))<asfloat(v37)); // 0047ac
        if (ex) v37 = (vcc ? v36 : asuint(1.0f)); // 0047b4
        ex = m0; // 0047b8
        if (ex) v46 = asuint(mul_legacy(asfloat(v37), asfloat(v45))); // 0047bc
    }
    live = live || j_047c0; // 0047c0
    if (live) {
        ex = m32; // 0047c0
        if (ex) v36 = asuint(fadd(-1.0f, asfloat(v46))); // 0047c4
        if (ex) v37 = asuint(saturate(mul_legacy(asfloat(v39), asfloat(v2)))); // 0047c8
        if (ex) v36 = asuint(fmad(asfloat(v36), asfloat(v38), 1.0f)); // 0047d0
        if (ex) v38 = asuint(fsub(asfloat(v46), asfloat(v36))); // 0047d8
        if (ex) v36 = asuint(saturate(fmad(asfloat(v38), asfloat(v37), asfloat(v36)))); // 0047dc
        if (ex) v20 = asuint(mul_legacy(asfloat(v36), asfloat(v20))); // 0047e4
    }
    live = live || j_047e8; // 0047e8
    if (live) {
        ex = m28; // 0047e8
        if (ex) v36 = asuint(fsub(1.0f, asfloat(v20))); // 0047f4
        if (ex) v37 = asuint(fsub(1.0f, asfloat(v13))); // 0047f8
        if (ex) v38 = asuint(fsub(1.0f, asfloat(v14))); // 0047fc
        if (ex) v39 = asuint(fsub(1.0f, asfloat(v15))); // 004800
        { uint2 w = cbv_at(e_1_120, 88u); s0 = view_dword(w, 0u); } // 004808
        if (ex) v20 = asuint(fmad(asfloat(s0), asfloat(v36), asfloat(v20))); // 004814
        if (ex) v13 = asuint(fmad(asfloat(s0), asfloat(v37), asfloat(v13))); // 004818
        if (ex) v14 = asuint(fmad(asfloat(s0), asfloat(v38), asfloat(v14))); // 00481c
        if (ex) v15 = asuint(fmad(asfloat(s0), asfloat(v39), asfloat(v15))); // 004820
    }
    live = live || j_0f78c; // 00f78c
    if (live) {
        ex = m66; // 00f78c
        if (ex) v2 = asuint(sqrt_(asfloat(v20))); // 00f7a4
        vcc = ex && (0xffffffffu==v18); // 00f7a8
        if (ex) v16 = v13; // 00f7ac
        mark_tile = vcc; // 00f7b0 (epilogue tile-flag test)
        if (ex) v3 = v2; // 00f7b4
        if (ex) v4 = v2; // 00f7b8
        if (ex) v5 = v2; // 00f7bc
        if (ex) rwtex(list_word(0u, 0x7e0u))[uint2(v0, v1)] = float4(asfloat(v2), asfloat(v3), asfloat(v4), asfloat(v5)); // 00f7c4
        if (ex) rwtex(list_word(0u, 0x7c0u))[uint2(v0, v1)] = float4(asfloat(v13), asfloat(v14), asfloat(v15), asfloat(v16)); // 00f7cc
    }

    // Epilogue: tile-flag bit 14 update (wave-width independent)
    if (WaveActiveAnyTrue(mark_tile) && WaveIsFirstLane()) {
        uint e_780 = list_word(0u, 0x780u);
        uint2 w = raw_const(e_1_80, sh_1_80, 68u);
        uint2 wh = view_dword2(w, 0u);
        uint tw = (uint(asfloat(wh.x)) + 15u) >> 4u;
        uint th = (uint(asfloat(wh.y)) + 15u) >> 4u;
        uint idx = tw * th * 2u + (s104 >> 4u) * tw + (s94 >> 4u);
        uint cur = typed_rw_x(e_780, idx);
        typed_rw_store(e_780, idx, cur | 0x4000u);
    }
}
