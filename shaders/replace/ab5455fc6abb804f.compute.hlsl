// ab5455fc6abb804f: CS_ShadowRenderTiledCascadesAlpha v2 (256x1x1 Wave64-exact, Unified Path A/B, MAT_FLAGS_LUT, 32-bit mod9, kills 544 LIVE LanePairs spill)
#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };
cbuffer DirectCb128 : register(b128, space1) { uint4 cb128_rows[4096]; };
cbuffer DirectCb129 : register(b129, space1) { uint4 cb129_rows[4096]; };
cbuffer DirectCb130 : register(b130, space1) { uint4 cb130_rows[4096]; };
cbuffer DirectCb131 : register(b131, space1) { uint4 cb131_rows[4096]; };
cbuffer DirectCb132 : register(b132, space1) { uint4 cb132_rows[4096]; };
cbuffer DirectCb133 : register(b133, space1) { uint4 cb133_rows[4096]; };
cbuffer DirectCb134 : register(b134, space1) { uint4 cb134_rows[4096]; };
ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState samp_0 : register(s0, space0);
SamplerState samp_1 : register(s1, space0);
SamplerState samp_2 : register(s2, space0);
SamplerComparisonState samp_3 : register(s3, space0);
SamplerState samp_4 : register(s4, space0);

static const uint TITLE_SLOTS_END = TITLE_LIMIT;
static const uint MAX_BYTE = 2147483584u;
static const uint MAX_INDEX = 134217727u;

static const uint MAT_FLAGS_LUT[32] = {
    0x0u,     0x1u,     0x4u,     0x2u,     0x40u,    0x10u,    0x80u,    0x8u,
    0x1000u,  0x200u,   0x4000u,  0x8000u,  0x18000u, 0x5u,     0x8001u,  0x18001u,
    0x3u,     0x1001u,  0xcu,     0x2cu,    0xau,     0x422u,   0x622u,   0x240u,
    0x8040u,  0x8200u,  0x21000u, 0x21010u, 0x40000u, 0x2020u,  0x0u,     0x0u
};

groupshared uint wave_flags[16];

uint table_base(uint t) { return t == 0u ? ud[1].x : ud[1].y; }
uint list_word(uint t, uint b) { return table_lists.Load(((table_base(t) + b) >> 5u) << 2u); }
uint view_shift(uint e) { return view_shifts.Load(min(e, 2097151u) << 2u); }

ByteAddressBuffer heap_bab(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Buffer<float4> heap_buffer_f4(uint i) { Buffer<float4> r = ResourceDescriptorHeap[i]; return r; }
RWBuffer<float4> heap_rwbuffer(uint i) { RWBuffer<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_texture(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2D<uint4> heap_texture_u(uint i) { Texture2D<uint4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_texture_array(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }
RWTexture2D<float4> heap_rwtexture(uint i) { RWTexture2D<float4> r = ResourceDescriptorHeap[i]; return r; }

uint2 cbv_at(uint e, uint off)
{
    bool placed = (e >> 31u) != 0u;
    return uint2(min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT), (placed ? min((e << 4u) + off, MAX_BYTE) : off) >> 2u);
}
uint2 cbv_at_index(uint e, uint off)
{
    bool placed = (e >> 31u) != 0u;
    return uint2(min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT), min((placed ? (e << 4u) : 0u) + (off & 0xfffffffcu), MAX_BYTE) >> 2u);
}
uint2 raw_const(uint e, uint sh, uint off) { return uint2(min(e, NULL_SLOT), (off + sh) >> 2u); }
uint2 raw_at(uint e, uint sh, uint off)
{
    uint x = off + sh;
    return uint2(min(e, NULL_SLOT), min(x < sh ? off : x, MAX_BYTE) >> 2u);
}
uint view_dword(uint2 w, uint k) { return heap_bab(w.x).Load((w.y + k) << 2u); }
uint2 view_dword2(uint2 w, uint k) { return heap_bab(w.x).Load2((w.y + k) << 2u); }
uint3 view_dword3(uint2 w, uint k) { return heap_bab(w.x).Load3((w.y + k) << 2u); }
uint2 raw_const_t(uint t, uint b, uint off) { uint e = list_word(t, b); return raw_const(e, view_shift(e), off); }
uint2 raw_at_t(uint t, uint b, uint off) { uint e = list_word(t, b); return raw_at(e, view_shift(e), off); }

uint typed_f4_x(uint e, uint i) { return asuint(heap_buffer_f4(min(e, NULL_SLOT)).Load(min(i, MAX_INDEX)).x); }
uint typed_rw_x(uint e, uint i) { return asuint(heap_rwbuffer(min(e, NULL_SLOT))[min(i, MAX_INDEX)].x); }
void typed_rw_store(uint e, uint i, uint w) { heap_rwbuffer(min(e, NULL_SLOT))[min(i, MAX_INDEX)] = asfloat(uint4(w, w, w, w)); }

Texture2D<float4> tex(uint e) { return heap_texture(min(e, NULL_SLOT)); }
Texture2D<uint4> tex_u(uint e) { return heap_texture_u(min(e, NULL_SLOT)); }
Texture2DArray<float4> tex_array(uint e) { return heap_texture_array(min(e, NULL_SLOT)); }
RWTexture2D<float4> rwtex(uint e) { return heap_rwtexture(min(e, NULL_SLOT)); }

precise float fadd(float a, float b) { precise float r = a + b; return r; }
precise float fsub(float a, float b) { precise float r = a - b; return r; }
precise float fmul(float a, float b) { precise float r = a * b; return r; }
precise float fneg(float a) { precise float r = -0.0f - a; return r; }
precise float fmad(float a, float b, float c) { precise float r = mad(a, b, c); return r; }
precise float vmad(float a, float b, float c) { precise float p = a * b; precise float r = p + c; return r; }
precise float mul_legacy(float a, float b) { precise float p = a * b; return (a == 0.0f || b == 0.0f) ? 0.0f : p; }
precise float vmax(float a, float b) { return ((asuint(a) | asuint(b)) == 0x80000000u) ? 0.0f : max(a, b); }
precise float vmin(float a, float b) { return ((asuint(a) | asuint(b)) == 0x80000000u) ? -0.0f : min(a, b); }
precise float med3_f32(float a, float b, float c) { return vmax(vmin(a, b), vmin(vmax(a, b), c)); }
precise float rcp_(float a) { precise float r = 1.0f / a; return r; }
precise float rsq_(float a) { return rsqrt(a); }
precise float sqrt_(float a) { return sqrt(a); }
precise float exp2_(float a) { return exp2(a); }
precise float log2_(float a) { return log2(a); }
precise float trunc_(float a) { return trunc(a); }
precise float fract_(float a) { precise float f = a - floor(a); return vmin(f, asfloat(0x3f7fffffu)); }
precise float sin_turns(float x)
{
    precise float part = (x == 0.0f) ? x : x - round(x);
    precise float r = sin(part * 6.28318548f);
    return abs(part) == 0.5f ? 0.0f : r;
}
precise float cos_turns(float x)
{
    precise float part = (x == 0.0f) ? x : x - round(x);
    precise float r = cos(part * 6.28318548f);
    return abs(part) == 0.25f ? 0.0f : r;
}
uint bfe_u32(uint a, uint off, uint w)
{
    uint m = w >= 32u ? 0xffffffffu : ((1u << (w & 31u)) - 1u);
    return (a >> (off & 31u)) & m;
}
uint med3_i32(uint a, uint b, uint c) { int lo = min(int(a), int(b)), hi = max(int(a), int(b)); return uint(max(lo, min(hi, int(c)))); }

[numthreads(256, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u, v4 = 0u, v5 = 0u, v6 = 0u, v7 = 0u, v8 = 0u, v9 = 0u;
    uint v10 = 0u, v11 = 0u, v12 = 0u, v13 = 0u, v14 = 0u, v15 = 0u, v16 = 0u, v17 = 0u, v18 = 0u, v19 = 0u;
    uint v20 = 0u, v21 = 0u, v22 = 0u, v23 = 0u, v24 = 0u, v25 = 0u, v26 = 0u, v27 = 0u, v28 = 0u, v29 = 0u;
    uint v30 = 0u, v31 = 0u, v32 = 0u, v33 = 0u, v34 = 0u, v35 = 0u, v36 = 0u, v37 = 0u, v38 = 0u, v39 = 0u;
    uint v40 = 0u, v41 = 0u, v42 = 0u, v43 = 0u, v44 = 0u, v45 = 0u, v46 = 0u, v47 = 0u, v48 = 0u, v49 = 0u;
    uint v50 = 0u, v51 = 0u, v52 = 0u, v53 = 0u, v54 = 0u, v55 = 0u, v56 = 0u, v57 = 0u, v58 = 0u, v59 = 0u;
    uint v60 = 0u, v61 = 0u, v62 = 0u, v63 = 0u, v64 = 0u, v65 = 0u, v66 = 0u, v67 = 0u, v68 = 0u, v69 = 0u;
    uint v70 = 0u, v71 = 0u, v72 = 0u, v73 = 0u, v74 = 0u, v75 = 0u, v76 = 0u, v77 = 0u, v78 = 0u, v79 = 0u;
    uint v80 = 0u;
    uint s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u, s7 = 0u, s8 = 0u, s9 = 0u, s10 = 0u, s11 = 0u, s12 = 0u;
    uint s13 = 0u, s14 = 0u, s15 = 0u, s16 = 0u, s17 = 0u, s18 = 0u, s19 = 0u, s20 = 0u, s21 = 0u, s22 = 0u;
    uint s23 = 0u, s24 = 0u, s25 = 0u, s26 = 0u, s27 = 0u, s28 = 0u, s29 = 0u, s30 = 0u, s31 = 0u, s32 = 0u;
    uint s33 = 0u, s34 = 0u, s35 = 0u, s36 = 0u, s37 = 0u, s38 = 0u, s39 = 0u, s40 = 0u, s41 = 0u, s42 = 0u;
    uint s43 = 0u, s44 = 0u, s45 = 0u, s46 = 0u, s47 = 0u, s48 = 0u, s49 = 0u, s50 = 0u, s51 = 0u, s56 = 0u;
    uint s57 = 0u, s58 = 0u, s59 = 0u, s60 = 0u, s61 = 0u, s62 = 0u, s63 = 0u, s64 = 0u, s65 = 0u, s66 = 0u;
    uint s67 = 0u, s68 = 0u, s69 = 0u, s70 = 0u, s71 = 0u, s82 = 0u, s83 = 0u, s84 = 0u, s85 = 0u, s86 = 0u;
    uint s87 = 0u, s88 = 0u, s92 = 0u, s93 = 0u, s94 = 0u, s95 = 0u;
    bool m0 = false, m2 = false, m8 = false, m10 = false, m12 = false, m14 = false, m16 = false, m18 = false, m20 = false, m22 = false, m24 = false, m26 = false;
    bool m28 = false, m30 = false, m32 = false, m34 = false, m36 = false, m38 = false, m40 = false, m42 = false, m44 = false, m46 = false, m64 = false, m72 = false;
    bool m76 = false, m78 = false, m82 = false, m84 = false;
    bool ex = true, vcc = false, scc = false, live = true, is_path_b = false;
    bool j_0093c = false, j_00978 = false, j_0097c = false, j_009c4 = false, j_009cc = false, j_009d8 = false, j_009e4 = false, j_009e8 = false, j_00d3c = false, j_00eac = false;
    bool j_00ebc = false, j_00ec4 = false, j_00f68 = false, j_00f74 = false, j_00fd0 = false, j_00fd8 = false, j_0121c = false, j_01250 = false, j_01360 = false, j_01494 = false;
    bool j_0150c = false, j_01518 = false, j_01564 = false, j_015b8 = false, j_0160c = false, j_01a88 = false, j_01aac = false, j_01b00 = false, j_01b64 = false, j_01c00 = false;
    bool j_01c3c = false, j_01cc8 = false, j_01cd8 = false, j_02584 = false, j_02590 = false, j_025a4 = false, j_025b8 = false, j_03130 = false, j_034fc = false, j_03508 = false;
    bool j_03564 = false, j_03590 = false, j_035ec = false, j_039a4 = false, j_039ac = false, j_039d8 = false, j_039e8 = false, j_03ab0 = false, j_03ad8 = false, j_03b08 = false;
    bool j_03b2c = false, j_03b54 = false, j_03b68 = false, j_03b94 = false, j_03bc0 = false, j_03c30 = false, j_03c68 = false, j_03cc4 = false, j_03d2c = false, j_03d84 = false;
    bool j_03dc8 = false, j_03e3c = false, j_040bc = false, j_041a0 = false, j_0428c = false, j_04374 = false, j_0447c = false, j_04578 = false, j_04674 = false, j_04770 = false;
    bool j_0486c = false, j_04968 = false, j_04a64 = false, j_04b48 = false, j_04b78 = false, j_04bc8 = false, j_04c98 = false, j_04d70 = false, j_04e48 = false, j_04f68 = false;
    bool j_0504c = false, j_05130 = false, j_05214 = false, j_052f8 = false, j_053dc = false, j_054c4 = false, j_05598 = false, j_055c4 = false, j_055ec = false, j_09be4 = false;
    uint heap0_slot = NULL_SLOT;

    if (gi < 16u) wave_flags[gi] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint _ds = ud[2].x;
    uint s128 = _ds & 15u;
    uint s129 = (_ds >> 4u) & 15u;
    uint s130 = (_ds >> 8u) & 15u;
    uint s131 = (_ds >> 12u) & 15u;
    uint s132 = (_ds >> 16u) & 15u;
    uint s133 = (_ds >> 20u) & 15u;
    uint s134 = (_ds >> 24u) & 15u;
    uint e_0_140 = list_word(0u, 0x140u);
    uint e_0_360 = list_word(0u, 0x360u);
    uint e_0_3e0 = list_word(0u, 0x3e0u);
    uint e_0_420 = list_word(0u, 0x420u);
    uint e_0_540 = list_word(0u, 0x540u);
    uint e_0_6e0 = list_word(0u, 0x6e0u);
    uint e_1_0 = list_word(1u, 0x0u);
    uint e_1_80 = list_word(1u, 0x80u);
    uint e_1_e0 = list_word(1u, 0xe0u);
    uint e_1_120 = list_word(1u, 0x120u);
    uint sh_0_140 = view_shift(e_0_140);
    uint sh_1_0 = view_shift(e_1_0);
    uint sh_1_80 = view_shift(e_1_80);
    // ---- 0x00-0x110: tile word prologue ----
    v0 = gi & 15u;
    v1 = gi >> 4u;
    v5 = gi & 63u;
    {
        uint group = group_id.x + ud[1].w;
        uint k = (cb134_rows[s134].x & 31u) << 3u;
        uint2 w1 = raw_const_t(1u, 0x20u, k);
        uint tile = typed_rw_x(list_word(0u, 0x780u), view_dword(w1, 0u) + group);
        s87 = (tile & 0xffu) << 4u;
        s86 = ((tile >> 8u) & 0xffu) << 4u;
        s85 = tile >> 16u;
    }
    if (live) {
        { uint2 _w = raw_const(e_1_80, sh_1_80, 68u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s68 = _q0.x; s69 = _q0.y; s70 = _q0.z; s71 = _q0.w; } // 000fc
        s7 = 0x0u; // 00110
        if (ex) v0 = s87 + v0; // 00114
        if (ex) v1 = s86 + v1; // 00118
        if (ex) v3 = asuint(float(v0)); // 0011c
        if (ex) v4 = asuint(float(v1)); // 00120
        vcc = ex && (asfloat(s68) > asfloat(v3)); // 00128
        m0 = ex && (asfloat(s69) > asfloat(v4)); // 0012c
        m0 = vcc && m0; scc = m0; // 00134
        { bool _t = m0; m0 = ex; ex = ex && _t; scc = ex; } // 00138
        live = !(!ex); // 0013c -> end
    }
    if (live) {
        if (ex) v24 = asuint(float(int(v0))); // 00158
        if (ex) v30 = asuint(float(int(v1))); // 0015c
        if (ex) v2 = asuint(fadd(0.5f, asfloat(v24))); // 00178
        if (ex) v22 = uint(asfloat(v24)); // 0017c
        if (ex) v21 = uint(asfloat(v30)); // 00180
        if (ex) v3 = asuint(mul_legacy(asfloat(s70), asfloat(v2))); // 00194
        if (ex) v4 = asuint(fadd(0.5f, asfloat(v30))); // 001a0
        s88 = s85 & 0x2004u; scc = (s88 != 0u); // 001a4
        s84 = 0x40b84a12u; // 001ac
        if (ex) v6 = asuint(fmad(asfloat(v3), 2.0f, -1.0f)); // 001b4
        scc = (s88 == 0x0u); // 001bc
        { uint2 _w = cbv_at(e_1_e0, 32u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s64 = _q0.x; s65 = _q0.y; s66 = _q0.z; s67 = _q0.w; } // 001c4
        { uint4 _q0 = cb128_rows[s128 + 2u]; s0 = _q0.x; s1 = _q0.y; s2 = _q0.z; s3 = _q0.w; } // 001cc (dcb128)
        if (ex) { float4 _t = tex(list_word(0u, 0x680u)).Load(int3(uint2(v22, v21), 0)); v36 = asuint(_t.x); v37 = asuint(_t.y); v38 = asuint(_t.z); v39 = asuint(_t.w); } // 001d4
        { s82 = cb128_rows[s128 + 4u][0]; s83 = cb128_rows[s128 + 4u][1]; } // 001e0 (dcb128)
        if (ex) v4 = asuint(mul_legacy(asfloat(s71), asfloat(v4))); // 001e8
        if (ex) { float4 _t = tex(list_word(0u, 0x3c0u)).Load(int3(uint2(v22, v21), 0)); v2 = asuint(_t.w); } // 001ec
        if (ex) { float4 _t = tex(list_word(0u, 0x560u)).Load(int3(uint2(v22, v21), 0)); v18 = asuint(_t.x); v19 = asuint(_t.z); v20 = asuint(_t.w); } // 001f8
        if (ex) { float4 _t = tex(e_0_540).Load(int3(uint2(v22, v21), 0)); v5 = asuint(_t.x); } // 00204
        { uint4 _q0 = cb128_rows[s128 + 0u]; s16 = _q0.x; s17 = _q0.y; s18 = _q0.z; s19 = _q0.w; uint4 _q4 = cb128_rows[s128 + 1u]; s20 = _q4.x; s21 = _q4.y; s22 = _q4.z; s23 = _q4.w; } // 00210 (dcb128)
        { uint2 _w = cbv_at(e_1_e0, 0u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s8 = _q0.x; s9 = _q0.y; s10 = _q0.z; s11 = _q0.w; uint4 _q4 = _b.Load4(_o + 16u); s12 = _q4.x; s13 = _q4.y; s14 = _q4.z; s15 = _q4.w; } // 00218
        if (ex) v7 = asuint(fmad(asfloat(v4), -2.0f, 1.0f)); // 00220
        { uint2 _w = raw_const(e_0_140, sh_0_140, 308u); s88 = view_dword(_w, 0u); } // 00228
        if (ex) { uint4 _t = tex_u(list_word(0u, 0x320u)).Load(int3(uint2(v22, v21), 0)); v8 = _t.y; } // 00230
        m76 = scc ? ex : false; // 0023c
        if (ex) { float4 _t = tex(list_word(0u, 0x440u)).Load(int3(uint2(v22, v21), 0)); v13 = asuint(_t.y); v14 = asuint(_t.z); v15 = asuint(_t.w); } // 00240
        s3 = s85 & 0x8u; scc = (s3 != 0u); // 00250
        scc = (s3 == 0x0u); // 00254
        m72 = scc ? ex : false; // 00258
        if (ex) v6 = asuint(fadd(asfloat(s82), asfloat(v6))); // 0025c
        if (ex) v7 = asuint(fadd(asfloat(s83), asfloat(v7))); // 00260
        if (ex) v6 = asuint(mul_legacy(asfloat(s19), asfloat(v6))); // 00264
        if (ex) v7 = asuint(mul_legacy(asfloat(s23), asfloat(v7))); // 00268
        if (ex) v12 = asuint(mul_legacy(asfloat(s16), asfloat(v6))); // 0026c
        if (ex) v16 = asuint(mul_legacy(asfloat(s17), asfloat(v6))); // 00270
        if (ex) v6 = asuint(mul_legacy(asfloat(s18), asfloat(v6))); // 00274
        if (ex) v12 = asuint(fmad(asfloat(s20), asfloat(v7), asfloat(v12))); // 00278
        if (ex) v16 = asuint(fmad(asfloat(s21), asfloat(v7), asfloat(v16))); // 0027c
        if (ex) v6 = asuint(fmad(asfloat(s22), asfloat(v7), asfloat(v6))); // 00280
        if (ex) v28 = asuint(fsub(asfloat(v12), asfloat(s0))); // 00284
        if (ex) v26 = asuint(fsub(asfloat(v16), asfloat(s1))); // 00288
        if (ex) v27 = asuint(fsub(asfloat(v6), asfloat(s2))); // 0028c
        m0 = ex; // 00290
        if (ex) v32 = asuint(mul_legacy(asfloat(s8), asfloat(v28))); // 00294
        if (ex) v33 = asuint(mul_legacy(asfloat(s9), asfloat(v28))); // 00298
        if (ex) v34 = asuint(mul_legacy(asfloat(s10), asfloat(v28))); // 0029c
        if (ex) v32 = asuint(fmad(asfloat(s12), asfloat(v26), asfloat(v32))); // 002a0
        if (ex) v33 = asuint(fmad(asfloat(s13), asfloat(v26), asfloat(v33))); // 002a4
        if (ex) v34 = asuint(fmad(asfloat(s14), asfloat(v26), asfloat(v34))); // 002a8
        if (ex) v32 = asuint(fmad(asfloat(s64), asfloat(v27), asfloat(v32))); // 002ac
        if (ex) v33 = asuint(fmad(asfloat(s65), asfloat(v27), asfloat(v33))); // 002b0
        if (ex) v34 = asuint(fmad(asfloat(s66), asfloat(v27), asfloat(v34))); // 002b4
        if (ex) v9 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v37))); // 002bc
        if (ex) v10 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v38))); // 002c4
        if (ex) v11 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v39))); // 002cc
        if (ex) v2 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v2))); // 002d8
        if (ex) v16 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v19))); // 002e4
        if (ex) v9 = uint(asfloat(v9)); // 002ec
        if (ex) v10 = uint(asfloat(v10)); // 002f0
        if (ex) v11 = uint(asfloat(v11)); // 002f4
        if (ex) v19 = uint(asfloat(v2)); // 002f8
        if (ex) v2 = 0x7fffffffu & v5; // 00300
        if (ex) v9 = (v10 << (0x8u & 31u)) | v9; // 00308
        if (ex) v29 = 0x1fu & v19; // 00310
        if (ex) v10 = (v11 << (0x10u & 31u)) | v9; // 00314
        if (ex) v9 = 0xfffu & v9; // 0031c
        if (ex) v10 = bfe_u32(v10, 0xcu, 0xcu); // 00324
        if (ex) v9 = asuint(float(v9)); // 0032c
        if (ex) v10 = asuint(float(v10)); // 00330
        if (ex) v9 = asuint(fmad(asfloat(0x3a000801u), asfloat(v9), -1.0f)); // 00334
        if (ex) v10 = asuint(fmad(asfloat(0x3a000801u), asfloat(v10), -1.0f)); // 00340
        if (ex) v11 = asuint(fsub(1.0f, abs(asfloat(v9)))); // 0034c
        vcc = ex && (0.0f <= asfloat(v10)); // 00354
        if (ex) v11 = asuint(fsub(asfloat(v11), abs(asfloat(v10)))); // 00358
        if (ex) v17 = asuint(saturate(vmax(fneg(asfloat(v11)), fneg(asfloat(v11))))); // 00360
        if (ex) v7 = vcc ? (v17 ^ 0x80000000u) : v17; // 00368
        vcc = ex && (0.0f <= asfloat(v9)); // 00370
        if (ex) v7 = asuint(fadd(asfloat(v7), asfloat(v10))); // 00374
        if (ex) v12 = vcc ? (v17 ^ 0x80000000u) : v17; // 00378
        if (ex) v17 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v20))); // 00380
        if (ex) v10 = asuint(fmad(asfloat(v18), 2.0f, -1.0f)); // 00388
        if (ex) v6 = asuint(fadd(asfloat(v12), asfloat(v9))); // 00390
        if (ex) v9 = asuint(mul_legacy(asfloat(v7), asfloat(v7))); // 00394
        if (ex) v12 = asuint(fmad(asfloat(v18), asfloat(s84), asfloat(0xc0384a12u))); // 00398
        if (ex) v23 = uint(asfloat(v17)); // 003a4
        if (ex) v9 = asuint(fmad(asfloat(v6), asfloat(v6), asfloat(v9))); // 003a8
        if (ex) v10 = asuint(mul_legacy(asfloat(v12), abs(asfloat(v10)))); // 003ac
        if (ex) v12 = uint(asfloat(v16)); // 003b4
        if (ex) v9 = asuint(fmad(asfloat(v11), asfloat(v11), asfloat(v9))); // 003b8
        if (ex) v35 = asuint(mul_legacy(asfloat(s88), asfloat(v10))); // 003bc
        if (ex) v31 = (v23 << (0x8u & 31u)) | v12; // 003c0
        if (ex) v12 = 0x0u; // 003c8
        if (ex) v9 = asuint(rsq_(asfloat(v9))); // 003cc
        if (ex) v6 = asuint(mul_legacy(asfloat(v6), asfloat(v9))); // 003d0
        if (ex) v7 = asuint(mul_legacy(asfloat(v7), asfloat(v9))); // 003d4
        if (ex) v5 = asuint(mul_legacy(asfloat(v9), asfloat(v11))); // 003d8
        if (ex) v12 = MAT_FLAGS_LUT[v29]; // 003dc-005e4 LUT
        if (ex) v9 = asuint(float(int(v22))); // 005ec
        if (ex) v10 = asuint(fadd(asfloat(s68), -1.0f)); // 005f0
        if (ex) v11 = asuint(fadd(asfloat(s69), -1.0f)); // 00600
        if (ex) v39 = v15; // 0060c
        if (ex) v36 = asuint(fsub(1.0f, asfloat(v36))); // 00610
        vcc = ex && (asfloat(v9) == asfloat(v10)); // 00614
        if (ex) v10 = asuint(int(asfloat(v10))); // 00618
        if (ex) v17 = asuint(int(asfloat(v11))); // 0061c
        if (ex) v9 = asuint(fmul(fadd(asfloat(v9), 0.5f), 2.0f)); // 00620
        m24 = ex; // 00628
        if (ex) v16 = vcc ? 0xffffffffu : 0x1u; // 0062c
        if (ex) v20 = med3_i32(v21, 0x0u, v17); // 00634
        if (ex) v9 = asuint(fmad(asfloat(v9), asfloat(s70), -1.0f)); // 0063c
        if (ex) v19 = v16 + v22; // 00644
        if (ex) v19 = med3_i32(v19, 0x0u, v10); // 00648
        if (ex) v10 = med3_i32(v22, 0x0u, v10); // 00650
        if (ex) { float4 _t = tex(e_0_540).Load(int3(uint2(v19, v20), 0)); v19 = asuint(_t.x); } // 0065c
        if (ex) v20 = asuint(float(int(v21))); // 00664
        vcc = ex && (asfloat(v20) == asfloat(v11)); // 00668
        if (ex) v23 = vcc ? 0xffffffffu : 0x1u; // 0066c
        if (ex) v11 = v23 + v21; // 00674
        vcc = ex && (v16 != v23); // 00678
        if (ex) v11 = med3_i32(v11, 0x0u, v17); // 0067c
        if (ex) { float4 _t = tex(e_0_540).Load(int3(uint2(v10, v11), 0)); v17 = asuint(_t.x); } // 00684
        if (ex) v10 = asuint(fmul(fadd(asfloat(v20), 0.5f), 2.0f)); // 00694
        if (ex) v11 = asuint(fmul(float(int(v23)), 2.0f)); // 0069c
        if (ex) v23 = vcc ? 0xbf800000u : 0x3f800000u; // 006a4
        if (ex) v10 = asuint(fmad(fneg(asfloat(v10)), asfloat(s71), 1.0f)); // 006ac
        { uint2 _w = raw_const(e_1_80, sh_1_80, 8u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s8 = _q0.x; s9 = _q0.y; s10 = _q0.z; s11 = _q0.w; uint4 _q4 = _b.Load4(_o + 16u); s12 = _q4.x; s13 = _q4.y; s14 = _q4.z; s15 = _q4.w; } // 006b8
        { uint2 _w = raw_const(e_1_80, sh_1_80, 40u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s0 = _q0.x; s1 = _q0.y; s2 = _q0.z; s3 = _q0.w; } // 006c0
        if (ex) v25 = asuint(fadd(asfloat(s9), 1.0f)); // 006cc
        if (ex) v20 = asuint(fmad(asfloat(s11), asfloat(v10), asfloat(s12))); // 006d4
        if (ex) v37 = asuint(fmad(asfloat(s14), asfloat(v10), asfloat(s15))); // 006dc
        if (ex) v38 = asuint(fmad(asfloat(v10), asfloat(s1), asfloat(s2))); // 006e4
        if (ex) v10 = asuint(fmad(fneg(asfloat(v11)), asfloat(s71), asfloat(v10))); // 006ec
        if (ex) v11 = asuint(fmul(float(int(v16)), 2.0f)); // 006f4
        if (ex) v2 = asuint(fsub(asfloat(v25), asfloat(v2))); // 006fc
        if (ex) v40 = asuint(fmad(asfloat(s11), asfloat(v10), asfloat(s12))); // 00700
        if (ex) v41 = asuint(fmad(asfloat(s14), asfloat(v10), asfloat(s15))); // 00708
        if (ex) v42 = asuint(fmad(asfloat(v10), asfloat(s1), asfloat(s2))); // 00710
        if (ex) v11 = asuint(fmad(asfloat(v11), asfloat(s70), asfloat(v9))); // 00718
        if (ex) v2 = asuint(rcp_(asfloat(v2))); // 00720
        if (ex) v40 = asuint(fmad(asfloat(s10), asfloat(v9), asfloat(v40))); // 00724
        if (ex) v41 = asuint(fmad(asfloat(s13), asfloat(v9), asfloat(v41))); // 00728
        if (ex) v42 = asuint(fmad(asfloat(s0), asfloat(v9), asfloat(v42))); // 0072c
        if (ex) v20 = asuint(fmad(asfloat(s10), asfloat(v11), asfloat(v20))); // 00730
        if (ex) v37 = asuint(fmad(asfloat(s13), asfloat(v11), asfloat(v37))); // 00734
        if (ex) v38 = asuint(fmad(asfloat(s0), asfloat(v11), asfloat(v38))); // 00738
        if (ex) v2 = asuint(mul_legacy(asfloat(s8), asfloat(v2))); // 0073c
        if (ex) v11 = asuint(mul_legacy(asfloat(v2), asfloat(v28))); // 00740
        if (ex) v10 = asuint(mul_legacy(asfloat(v2), asfloat(v27))); // 00744
        if (ex) v9 = asuint(fsub(asfloat(v25), abs(asfloat(v19)))); // 0074c
        if (ex) v9 = asuint(rcp_(asfloat(v9))); // 00754
        if (ex) v19 = asuint(mul_legacy(asfloat(s8), asfloat(v9))); // 00758
        if (ex) v9 = asuint(mul_legacy(asfloat(v2), asfloat(v26))); // 0075c
        if (ex) v20 = asuint(fmad(asfloat(v20), asfloat(v19), fneg(asfloat(v11)))); // 00760
        if (ex) v37 = asuint(fmad(asfloat(v37), asfloat(v19), fneg(asfloat(v9)))); // 00768
        if (ex) v19 = asuint(fmad(asfloat(v38), asfloat(v19), fneg(asfloat(v10)))); // 00770
        if (ex) v17 = asuint(fsub(asfloat(v25), abs(asfloat(v17)))); // 0077c
        if (ex) v17 = asuint(rcp_(asfloat(v17))); // 00784
        if (ex) v17 = asuint(mul_legacy(asfloat(s8), asfloat(v17))); // 00788
        if (ex) v38 = asuint(fmad(asfloat(v42), asfloat(v17), fneg(asfloat(v10)))); // 0078c
        if (ex) v40 = asuint(fmad(asfloat(v40), asfloat(v17), fneg(asfloat(v11)))); // 00794
        if (ex) v17 = asuint(fmad(asfloat(v41), asfloat(v17), fneg(asfloat(v9)))); // 0079c
        if (ex) v41 = asuint(mul_legacy(asfloat(v38), asfloat(v37))); // 007a4
        if (ex) v41 = asuint(fmad(asfloat(v17), asfloat(v19), fneg(asfloat(v41)))); // 007a8
        if (ex) v19 = asuint(mul_legacy(asfloat(v40), asfloat(v19))); // 007b0
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v20))); // 007b4
        if (ex) v19 = asuint(fmad(asfloat(v38), asfloat(v20), fneg(asfloat(v19)))); // 007b8
        if (ex) v17 = asuint(fmad(asfloat(v40), asfloat(v37), fneg(asfloat(v17)))); // 007c0
        if (ex) v37 = 0x80u & v12; // 007c8
        if (ex) v16 = asuint(mul_legacy(asfloat(v19), asfloat(v19))); // 007d0
        if (ex) v16 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v16))); // 007d4
        if (ex) v16 = asuint(fmad(asfloat(v17), asfloat(v17), asfloat(v16))); // 007d8
        if (ex) v16 = asuint(rsq_(asfloat(v16))); // 007dc
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v23))); // 007e0
        if (ex) v20 = asuint(mul_legacy(asfloat(v16), asfloat(v19))); // 007e4
        if (ex) v19 = asuint(mul_legacy(asfloat(v16), asfloat(v41))); // 007e8
        if (ex) v17 = asuint(mul_legacy(asfloat(v16), asfloat(v17))); // 007ec
        if (ex) v23 = asuint(mul_legacy(asfloat(v20), asfloat(v20))); // 007f0
        if (ex) v23 = asuint(fmad(asfloat(v19), asfloat(v19), asfloat(v23))); // 007f4
        if (ex) v23 = asuint(fmad(asfloat(v17), asfloat(v17), asfloat(v23))); // 007f8
        if (ex) v23 = asuint(rsq_(asfloat(v23))); // 007fc
        if (ex) v19 = asuint(mul_legacy(asfloat(v19), asfloat(v23))); // 00800
        if (ex) v16 = asuint(mul_legacy(asfloat(v20), asfloat(v23))); // 00804
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v23))); // 00808
        ex = ex && (0x0u == v37); // 0080c
        j_00fd8 = j_00fd8 || (!ex); live = !(!ex); // 00810
    }
    if (live) {
        if (ex) v20 = 0x2400u & v12; // 00814
        m26 = ex; // 0081c
        ex = ex && (0x0u == v20); // 00820
        j_009e8 = j_009e8 || (!ex); live = !(!ex); // 00824
    }
    if (live) {
        if (ex) v14 = 0x5u & v12; // 00828
        if (ex) v13 = 0x0u; // 0082c
        m8 = ex; // 00830
        ex = ex && (0x5u != v14); // 00834
        j_009e4 = j_009e4 || (!ex); live = !(!ex); // 00838
    }
    if (live) {
        if (ex) v13 = 0x8001u & v12; // 0083c
        if (ex) v14 = 0x3u & v12; // 00844
        if (ex) v18 = 0x1001u & v12; // 00848
        m2 = ex && (0x8001u == v13); // 00850
        vcc = ex && (0x3u == v14); // 0085c
        m0 = ex && (0x1001u == v18); // 00860
        if (ex) v13 = 0x0u; // 0086c
        m2 = m2 || vcc; scc = m2; // 00870
        m0 = m0 || m2; scc = m0; // 00874
        m0 = (m0 != true); scc = m0; // 00878
        { bool _t = m0; m2 = ex; ex = ex && _t; scc = ex; } // 0087c
        j_009e4 = j_009e4 || (!ex); live = !(!ex); // 00880
    }
    if (live) {
        if (ex) v13 = 0xcu & v12; // 00884
        m10 = ex; // 00888
        ex = ex && (0xcu == v13); // 0088c
        if (ex) v13 = 0x10u | v12; // 00890
        vcc = ex && (0.0f < asfloat(v15)); // 00894
        if (ex) v14 = vcc ? v13 : v12; // 00898
        ex = m10 && (!ex); scc = ex; // 0089c
        j_009d8 = j_009d8 || (!ex); live = !(!ex); // 008a0
    }
    if (live) {
        if (ex) v13 = 0xau & v12; // 008a4
        m12 = ex; // 008a8
        ex = ex && (0xau == v13); // 008ac
        if (ex) v13 = 0x10u | v12; // 008b0
        vcc = ex && (0.0f < asfloat(v15)); // 008b4
        if (ex) v14 = vcc ? v13 : v12; // 008b8
        ex = m12 && (!ex); scc = ex; // 008bc
        j_009d8 = j_009d8 || (!ex); live = !(!ex); // 008c0
    }
    if (live) {
        if (ex) v14 = 0x8040u & v12; // 008c4
        if (ex) v13 = 0x0u; // 008cc
        m14 = ex; // 008d0
        ex = ex && (0x8040u != v14); // 008d4
        j_009cc = j_009cc || (!ex); live = !(!ex); // 008dc
    }
    if (live) {
        if (ex) v13 = 0x1000u & v12; // 008e0
        m16 = ex; // 008e8
        ex = ex && (0x0u == v13); // 008ec
        j_0097c = j_0097c || (!ex); live = !(!ex); // 008f0
    }
    if (live) {
        if (ex) v13 = 0x10u & v12; // 008f4
        m18 = ex; // 008f8
        ex = ex && (0x0u == v13); // 008fc
        j_0093c = j_0093c || (!ex); live = !(!ex); // 00900
    }
    if (live) {
        if (ex) v18 = 0x4201u & v12; // 00904
        if (ex) v13 = 0x0u; // 0090c
        if (ex) v14 = v12; // 00910
        m20 = ex; // 00914
        ex = ex && (0x0u == v18); // 00918
        vcc = ex && (0x0u != v12); // 0091c
        m0 = ex && (0.0f < asfloat(v15)); // 00920
        if (ex) v14 = 0x10u | v12; // 00928
        vcc = m0 && vcc; scc = vcc; // 0092c
        if (ex) v13 = vcc ? v15 : 0x0u; // 00930
        if (ex) v14 = vcc ? v14 : v12; // 00934
        ex = m20; // 00938
    }
    live = live || j_0093c; // 0093c
    if (live) {
        ex = m18 && (!ex); scc = ex; // 0093c
        j_00978 = j_00978 || (!ex); live = !(!ex); // 00940
    }
    if (live) {
        m0 = ex; // 00944
        ex = ex && (0x1bu == v29); // 00948
        if (ex) v13 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v15))); // 0094c
        if (ex) v13 = uint(asfloat(v13)); // 00954
        if (ex) v13 = bfe_u32(v13, 0x4u, 0x4u); // 00958
        if (ex) v13 = asuint(float(v13 & 255u)); // 00960
        if (ex) v39 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(v13))); // 00964
        ex = m0; // 0096c
        if (ex) v14 = v12; // 00970
        if (ex) v13 = v39; // 00974
    }
    live = live || j_00978; // 00978
    if (live) {
        ex = m18; // 00978
    }
    live = live || j_0097c; // 0097c
    if (live) {
        ex = m16 && (!ex); scc = ex; // 0097c
        j_009c4 = j_009c4 || (!ex); live = !(!ex); // 00980
    }
    if (live) {
        if (ex) v14 = 0x20010u & v12; // 00984
        if (ex) v13 = 0x0u; // 0098c
        m0 = ex; // 00990
        ex = ex && (0x20010u == v14); // 00994
        if (ex) v13 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v15))); // 0099c
        if (ex) v13 = uint(asfloat(v13)); // 009a4
        if (ex) v13 = bfe_u32(v13, 0x4u, 0x4u); // 009a8
        if (ex) v13 = asuint(float(v13 & 255u)); // 009b0
        if (ex) v13 = asuint(mul_legacy(asfloat(0x3d888889u), asfloat(v13))); // 009b4
        ex = m0; // 009bc
        if (ex) v14 = v12; // 009c0
    }
    live = live || j_009c4; // 009c4
    if (live) {
        ex = m16; // 009c4
        if (ex) v12 = v14; // 009c8
    }
    live = live || j_009cc; // 009cc
    if (live) {
        ex = m14; // 009cc
        if (ex) v14 = v12; // 009d0
        if (ex) v39 = v13; // 009d4
    }
    live = live || j_009d8; // 009d8
    if (live) {
        ex = m10; // 009d8
        if (ex) v12 = v14; // 009dc
        if (ex) v13 = v39; // 009e0
    }
    live = live || j_009e4; // 009e4
    if (live) {
        ex = m8; // 009e4
    }
    live = live || j_009e8; // 009e8
    if (live) {
        ex = m26 && (!ex); scc = ex; // 009e8
        j_00fd0 = j_00fd0 || (!ex); live = !(!ex); // 009ec
    }
    if (live) {
        if (ex) v15 = asuint(float(v21)); // 00a08
        if (ex) v20 = asuint(float(v22)); // 00a0c
        if (ex) v39 = 0x2000u & v12; // 00a10
        if (ex) v20 = asuint(fmad(asfloat(s68), asfloat(v15), asfloat(v20))); // 00a18
        if (ex) v15 = uint(asfloat(v20)); // 00a1c
        if (ex) v20 = v15 >> (0x5u & 31u); // 00a20
        if (ex) v15 = 0x1u << (v15 & 31u); // 00a24
        if (ex) { float4 _t = tex(list_word(0u, 0x480u)).Load(int3(uint2(v22, v21), 0)); v44 = asuint(_t.x); v45 = asuint(_t.y); v46 = asuint(_t.z); v47 = asuint(_t.w); } // 00a30
        m20 = ex; // 00a40
        if (ex) v48 = typed_f4_x(list_word(0u, 0xa0u), v20); // 00a44
        if (ex) { float4 _t = tex(list_word(0u, 0x740u)).Load(int3(uint2(v22, v21), 0)); v40 = asuint(_t.x); v41 = asuint(_t.y); v42 = asuint(_t.z); v43 = asuint(_t.w); } // 00a4c
        if (ex) v20 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v44))); // 00a5c
        if (ex) v23 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v45))); // 00a64
        if (ex) v37 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v46))); // 00a6c
        if (ex) v15 = v15 & v48; // 00a78
        if (ex) v20 = uint(asfloat(v20)); // 00a7c
        if (ex) v23 = uint(asfloat(v23)); // 00a80
        if (ex) v37 = uint(asfloat(v37)); // 00a84
        if (ex) v20 = (v23 << (0x8u & 31u)) | v20; // 00a88
        if (ex) v23 = (v37 << (0x10u & 31u)) | v20; // 00a90
        if (ex) v20 = 0xfffu & v20; // 00a98
        if (ex) v23 = bfe_u32(v23, 0xcu, 0xcu); // 00aa0
        if (ex) v20 = asuint(float(v20)); // 00aa8
        if (ex) v23 = asuint(float(v23)); // 00aac
        if (ex) v20 = asuint(fmad(asfloat(0x3a000801u), asfloat(v20), -1.0f)); // 00ab0
        if (ex) v23 = asuint(fmad(asfloat(0x3a000801u), asfloat(v23), -1.0f)); // 00abc
        if (ex) v37 = asuint(fsub(1.0f, abs(asfloat(v20)))); // 00ac8
        vcc = ex && (0.0f <= asfloat(v23)); // 00ad0
        if (ex) v44 = asuint(fsub(asfloat(v37), abs(asfloat(v23)))); // 00ad4
        if (ex) v37 = asuint(saturate(vmax(fneg(asfloat(v44)), fneg(asfloat(v44))))); // 00adc
        if (ex) v38 = vcc ? (v37 ^ 0x80000000u) : v37; // 00ae4
        vcc = ex && (0.0f <= asfloat(v20)); // 00aec
        if (ex) v38 = asuint(fadd(asfloat(v38), asfloat(v23))); // 00af0
        if (ex) v37 = vcc ? (v37 ^ 0x80000000u) : v37; // 00af4
        if (ex) v23 = asuint(mul_legacy(asfloat(v38), asfloat(v38))); // 00afc
        if (ex) v20 = asuint(fadd(asfloat(v37), asfloat(v20))); // 00b00
        if (ex) v37 = asuint(fsub(1.0f, asfloat(v47))); // 00b04
        if (ex) v23 = asuint(fmad(asfloat(v20), asfloat(v20), asfloat(v23))); // 00b08
        if (ex) v23 = asuint(fmad(asfloat(v44), asfloat(v44), asfloat(v23))); // 00b0c
        if (ex) v45 = asuint(rsq_(asfloat(v23))); // 00b10
        if (ex) v23 = asuint(mul_legacy(asfloat(v20), asfloat(v45))); // 00b14
        if (ex) v38 = asuint(mul_legacy(asfloat(v38), asfloat(v45))); // 00b18
        if (ex) v20 = asuint(mul_legacy(asfloat(v45), asfloat(v44))); // 00b1c
        ex = ex && (0x0u == v39); // 00b20
        j_00ec4 = j_00ec4 || (!ex); live = !(!ex); // 00b24
    }
    if (live) {
        if (ex) v39 = v12 >> (0xau & 31u); // 00b28
        if (ex) v44 = 0x0u; // 00b2c
        m22 = ex; // 00b30
        if (ex) v43 = 0x1u & v39; // 00b38
        if (ex) v39 = 0x0u; // 00b3c
        ex = ex && (0x1u == v43); // 00b40
        j_00ebc = j_00ebc || (!ex); live = !(!ex); // 00b44
    }
    if (live) {
        if (ex) v18 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v18))); // 00b48
        if (ex) v35 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v41))); // 00b50
        if (ex) v41 = 0x0u; // 00b60
        if (ex) v47 = 0x3f800000u; // 00b64
        if (ex) v39 = uint(asfloat(v18)); // 00b68
        if (ex) v18 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v40))); // 00b6c
        if (ex) v40 = uint(asfloat(v35)); // 00b74
        if (ex) v44 = v41; // 00b78
        if (ex) v45 = v47; // 00b7c
        if (ex) v39 = bfe_u32(v39, 0x6u, 0x1u); // 00b80
        if (ex) v18 = uint(asfloat(v18)); // 00b88
        if (ex) v35 = v40 << (0x8u & 31u); // 00b8c
        if (ex) v43 = v41; // 00b90
        if (ex) v48 = v41; // 00b94
        if (ex) v46 = v41; // 00b98
        if (ex) v49 = v47; // 00b9c
        if (ex) v35 = (v35 & 0x700u) | v18; // 00ba0
        if (ex) v18 = 0x8u & v40; // 00bac
        if (ex) v40 = v41; // 00bb0
        if (ex) v50 = v5; // 00bb4
        if (ex) v51 = v7; // 00bb8
        if (ex) v52 = v6; // 00bbc
        vcc = ex && (0x0u == v18); // 00bc0
        m28 = ex; // 00bc4
        if (ex) v18 = vcc ? v42 : 0x0u; // 00bc8
        ex = ex && (0x7ffu != v35); // 00bcc
        j_00d3c = j_00d3c || (!ex); live = !(!ex); // 00bd4
    }
    if (live) {
        if (ex) v50 = v5; // 00be0
        if (ex) v51 = v7; // 00be4
        if (ex) v52 = v6; // 00be8
        m30 = ex; // 00bec
        if (ex) { uint2 _w = raw_at_t(0u, 0x1e0u, (v35 * 32u + 0x0u + 0u)); uint3 _q = view_dword3(_w, 0u); v53 = _q.x; v54 = _q.y; v55 = _q.z; } // 00bf4
        if (ex) { uint2 _w = raw_at_t(0u, 0x1e0u, (v35 * 32u + 0x0u + 12u)); uint3 _q = view_dword3(_w, 0u); v43 = _q.x; v44 = _q.y; v45 = _q.z; } // 00bfc
        if (ex) v40 = asuint(mul_legacy(asfloat(v54), asfloat(v44))); // 00c08
        if (ex) v40 = asuint(fmad(asfloat(v53), asfloat(v43), asfloat(v40))); // 00c0c
        if (ex) v40 = asuint(fmad(asfloat(v55), asfloat(v45), asfloat(v40))); // 00c10
        if (ex) v41 = asuint(fmad(asfloat(v44), fneg(asfloat(v40)), asfloat(v54))); // 00c14
        if (ex) v47 = asuint(fmad(asfloat(v43), fneg(asfloat(v40)), asfloat(v53))); // 00c1c
        if (ex) v40 = asuint(fmad(asfloat(v45), fneg(asfloat(v40)), asfloat(v55))); // 00c24
        if (ex) v46 = asuint(mul_legacy(asfloat(v41), asfloat(v41))); // 00c2c
        if (ex) v46 = asuint(fmad(asfloat(v47), asfloat(v47), asfloat(v46))); // 00c30
        if (ex) v46 = asuint(fmad(asfloat(v40), asfloat(v40), asfloat(v46))); // 00c34
        if (ex) v48 = asuint(rsq_(asfloat(v46))); // 00c38
        if (ex) v49 = asuint(mul_legacy(asfloat(v47), asfloat(v48))); // 00c3c
        if (ex) v47 = asuint(mul_legacy(asfloat(v45), asfloat(v53))); // 00c40
        if (ex) v46 = asuint(mul_legacy(asfloat(v41), asfloat(v48))); // 00c44
        if (ex) v41 = asuint(mul_legacy(asfloat(v44), asfloat(v55))); // 00c48
        if (ex) v40 = asuint(mul_legacy(asfloat(v40), asfloat(v48))); // 00c4c
        if (ex) v47 = asuint(fmad(asfloat(v43), asfloat(v55), fneg(asfloat(v47)))); // 00c50
        if (ex) v41 = asuint(fmad(asfloat(v45), asfloat(v54), fneg(asfloat(v41)))); // 00c58
        if (ex) v54 = asuint(mul_legacy(asfloat(v43), asfloat(v54))); // 00c60
        if (ex) v48 = asuint(mul_legacy(asfloat(v47), asfloat(v47))); // 00c64
        if (ex) v53 = asuint(fmad(asfloat(v44), asfloat(v53), fneg(asfloat(v54)))); // 00c68
        if (ex) v48 = asuint(fmad(asfloat(v41), asfloat(v41), asfloat(v48))); // 00c70
        if (ex) v48 = asuint(fmad(asfloat(v53), asfloat(v53), asfloat(v48))); // 00c74
        if (ex) v54 = asuint(rsq_(asfloat(v48))); // 00c78
        if (ex) v48 = asuint(mul_legacy(asfloat(v41), asfloat(v54))); // 00c7c
        if (ex) v47 = asuint(mul_legacy(asfloat(v47), asfloat(v54))); // 00c80
        if (ex) v41 = asuint(mul_legacy(asfloat(v53), asfloat(v54))); // 00c84
        ex = ex && (1.0f > asfloat(v42)); // 00c88
        j_00d3c = j_00d3c || (!ex); live = !(!ex); // 00c8c
    }
    if (live) {
        { s32 = cb131_rows[s131 + 3u][2]; s33 = cb131_rows[s131 + 3u][3]; } // 00c90 (dcb131)
        s0 = 0x0u; // 00ca0
        s1 = 0xc00000u; // 00ca4
        s2 = 0x18500000u; // 00cac
        s3 = 0x0u; // 00cb4
        if (ex) v42 = asuint(fsub(1.0f, asfloat(v42))); // 00cb8
        if (ex) v50 = asuint(mul_legacy(asfloat(s33), asfloat(v13))); // 00cc0
        if (ex) v51 = asuint(mul_legacy(asfloat(s33), asfloat(v14))); // 00cc4
        if (ex) { float4 _t = tex(list_word(0u, 0x2c0u)).SampleLevel(samp_0, float2(asfloat(v50), asfloat(v51)), 0.0f); v50 = asuint(_t.x); v51 = asuint(_t.y); } // 00cc8
        if (ex) v51 = asuint(fmad(asfloat(v51), 2.0f, -1.0f)); // 00cd8
        if (ex) v50 = asuint(fmad(asfloat(v50), 2.0f, -1.0f)); // 00ce0
        if (ex) v51 = asuint(mul_legacy(asfloat(s32), asfloat(v51))); // 00ce8
        if (ex) v50 = asuint(mul_legacy(asfloat(s32), asfloat(v50))); // 00cec
        if (ex) v52 = asuint(mul_legacy(asfloat(v51), asfloat(v47))); // 00cf0
        if (ex) v53 = asuint(mul_legacy(asfloat(v51), asfloat(v48))); // 00cf4
        if (ex) v51 = asuint(mul_legacy(asfloat(v51), asfloat(v41))); // 00cf8
        if (ex) v52 = asuint(fmad(asfloat(v50), asfloat(v46), asfloat(v52))); // 00cfc
        if (ex) v53 = asuint(fmad(asfloat(v50), asfloat(v49), asfloat(v53))); // 00d00
        if (ex) v51 = asuint(fmad(asfloat(v50), asfloat(v40), asfloat(v51))); // 00d04
        if (ex) v54 = asuint(fmad(asfloat(v52), asfloat(v42), asfloat(v7))); // 00d08
        if (ex) v50 = asuint(fmad(asfloat(v53), asfloat(v42), asfloat(v6))); // 00d10
        if (ex) v42 = asuint(fmad(asfloat(v51), asfloat(v42), asfloat(v5))); // 00d18
        if (ex) v52 = asuint(mul_legacy(asfloat(v54), asfloat(v54))); // 00d20
        if (ex) v52 = asuint(fmad(asfloat(v50), asfloat(v50), asfloat(v52))); // 00d24
        if (ex) v52 = asuint(fmad(asfloat(v42), asfloat(v42), asfloat(v52))); // 00d28
        if (ex) v53 = asuint(rsq_(asfloat(v52))); // 00d2c
        if (ex) v52 = asuint(mul_legacy(asfloat(v50), asfloat(v53))); // 00d30
        if (ex) v51 = asuint(mul_legacy(asfloat(v54), asfloat(v53))); // 00d34
        if (ex) v50 = asuint(mul_legacy(asfloat(v42), asfloat(v53))); // 00d38
    }
    live = live || j_00d3c; // 00d3c
    if (live) {
        ex = m28; // 00d3c
        if (ex) v38 = asuint(fsub(asfloat(v38), asfloat(v51))); // 00d40
        if (ex) v23 = asuint(fsub(asfloat(v23), asfloat(v52))); // 00d44
        if (ex) v20 = asuint(fsub(asfloat(v20), asfloat(v50))); // 00d48
        vcc = ex && (0x7ffu != v35); // 00d4c
        m0 = ex && (asfloat(0x3ca0a0a1u) < asfloat(v18)); // 00d54
        if (ex) v51 = asuint(fmad(asfloat(v38), asfloat(v37), asfloat(v51))); // 00d60
        if (ex) v52 = asuint(fmad(asfloat(v23), asfloat(v37), asfloat(v52))); // 00d64
        if (ex) v50 = asuint(fmad(asfloat(v20), asfloat(v37), asfloat(v50))); // 00d68
        if (ex) v35 = 0x1u | v12; // 00d6c
        m0 = m0 && vcc; scc = m0; // 00d70
        if (ex) v23 = asuint(mul_legacy(asfloat(v51), asfloat(v51))); // 00d74
        if (ex) v23 = asuint(fmad(asfloat(v52), asfloat(v52), asfloat(v23))); // 00d78
        if (ex) v23 = asuint(fmad(asfloat(v50), asfloat(v50), asfloat(v23))); // 00d7c
        if (ex) v20 = asuint(rsq_(asfloat(v23))); // 00d80
        if (ex) v23 = asuint(mul_legacy(asfloat(v20), asfloat(v52))); // 00d84
        if (ex) v38 = asuint(mul_legacy(asfloat(v20), asfloat(v51))); // 00d88
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v50))); // 00d8c
        { bool _t = m0; m8 = ex; ex = ex && _t; scc = ex; } // 00d90
        j_00eac = j_00eac || (!ex); live = !(!ex); // 00d94
    }
    if (live) {
        if (ex) v14 = asuint(fmad(asfloat(v14), 2.0f, -1.0f)); // 00d98
        if (ex) v13 = asuint(fmad(asfloat(v13), 2.0f, -1.0f)); // 00da0
        { uint4 _q0 = cb131_rows[s131 + 5u]; s0 = _q0.x; s1 = _q0.y; s2 = _q0.z; s3 = _q0.w; } // 00dac (dcb131)
        if (ex) v35 = 0x805u | v12; // 00db4
        { s10 = cb131_rows[s131 + 4u][0]; } // 00dbc (dcb131)
        if (ex) v36 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 00dc4
        if (ex) v42 = asuint(mul_legacy(asfloat(v46), asfloat(v13))); // 00dc8
        if (ex) v12 = asuint(mul_legacy(asfloat(v49), asfloat(v13))); // 00dcc
        if (ex) v36 = asuint(fmad(asfloat(v13), asfloat(v13), asfloat(v36))); // 00dd0
        if (ex) v42 = asuint(fmad(asfloat(v47), asfloat(v14), asfloat(v42))); // 00dd4
        if (ex) v13 = asuint(mul_legacy(asfloat(v40), asfloat(v13))); // 00dd8
        if (ex) v12 = asuint(fmad(asfloat(v48), asfloat(v14), asfloat(v12))); // 00ddc
        if (ex) v36 = asuint(sqrt_(asfloat(v36))); // 00de0
        if (ex) v46 = asuint(mul_legacy(asfloat(v42), asfloat(v42))); // 00de4
        if (ex) v13 = asuint(fmad(asfloat(v41), asfloat(v14), asfloat(v13))); // 00de8
        if (ex) v46 = asuint(fmad(asfloat(v12), asfloat(v12), asfloat(v46))); // 00dec
        if (ex) v36 = asuint(saturate(mul_legacy(asfloat(s0), asfloat(v36)))); // 00df4
        if (ex) v46 = asuint(fmad(asfloat(v13), asfloat(v13), asfloat(v46))); // 00dfc
        if (ex) v36 = asuint(log2_(asfloat(v36))); // 00e00
        if (ex) v14 = asuint(rsq_(asfloat(v46))); // 00e04
        if (ex) v36 = asuint(mul_legacy(asfloat(s2), asfloat(v36))); // 00e08
        if (ex) v12 = asuint(fmad(fneg(asfloat(v12)), asfloat(v14), fneg(asfloat(v43)))); // 00e0c
        if (ex) v36 = asuint(exp2_(asfloat(v36))); // 00e14
        if (ex) v13 = asuint(fmad(fneg(asfloat(v13)), asfloat(v14), fneg(asfloat(v45)))); // 00e18
        if (ex) v40 = asuint(mul_legacy(asfloat(s1), asfloat(v12))); // 00e20
        if (ex) v43 = asuint(fmad(asfloat(s1), asfloat(v12), asfloat(v43))); // 00e24
        if (ex) v12 = asuint(fmad(fneg(asfloat(v42)), asfloat(v14), fneg(asfloat(v44)))); // 00e28
        if (ex) v14 = asuint(mul_legacy(asfloat(s1), asfloat(v13))); // 00e30
        if (ex) v45 = asuint(fmad(asfloat(s1), asfloat(v13), asfloat(v45))); // 00e34
        if (ex) v43 = asuint(fmad(fneg(asfloat(v36)), asfloat(v40), asfloat(v43))); // 00e38
        if (ex) v40 = asuint(mul_legacy(asfloat(s1), asfloat(v12))); // 00e40
        if (ex) v44 = asuint(fmad(asfloat(s1), asfloat(v12), asfloat(v44))); // 00e44
        if (ex) v45 = asuint(fmad(fneg(asfloat(v36)), asfloat(v14), asfloat(v45))); // 00e48
        if (ex) v44 = asuint(fmad(fneg(asfloat(v36)), asfloat(v40), asfloat(v44))); // 00e50
        if (ex) v36 = s10; // 00e58
        if (ex) v12 = asuint(mul_legacy(asfloat(v44), asfloat(v44))); // 00e5c
        if (ex) v12 = asuint(fmad(asfloat(v43), asfloat(v43), asfloat(v12))); // 00e60
        if (ex) v12 = asuint(fmad(asfloat(v45), asfloat(v45), asfloat(v12))); // 00e64
        if (ex) v12 = asuint(rsq_(asfloat(v12))); // 00e68
        if (ex) v13 = asuint(fmad(asfloat(v43), asfloat(v12), fneg(asfloat(v6)))); // 00e6c
        if (ex) v6 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v6))); // 00e74
        if (ex) v13 = asuint(fmad(asfloat(v44), asfloat(v12), fneg(asfloat(v7)))); // 00e78
        if (ex) v12 = asuint(fmad(asfloat(v45), asfloat(v12), fneg(asfloat(v5)))); // 00e80
        if (ex) v7 = asuint(fmad(asfloat(v13), asfloat(v18), asfloat(v7))); // 00e88
        if (ex) v5 = asuint(fmad(asfloat(v12), asfloat(v18), asfloat(v5))); // 00e8c
        if (ex) v13 = asuint(mul_legacy(asfloat(v7), asfloat(v7))); // 00e90
        if (ex) v13 = asuint(fmad(asfloat(v6), asfloat(v6), asfloat(v13))); // 00e94
        if (ex) v13 = asuint(fmad(asfloat(v5), asfloat(v5), asfloat(v13))); // 00e98
        if (ex) v12 = asuint(rsq_(asfloat(v13))); // 00e9c
        if (ex) v6 = asuint(mul_legacy(asfloat(v6), asfloat(v12))); // 00ea0
        if (ex) v7 = asuint(mul_legacy(asfloat(v7), asfloat(v12))); // 00ea4
        if (ex) v5 = asuint(mul_legacy(asfloat(v5), asfloat(v12))); // 00ea8
    }
    live = live || j_00eac; // 00eac
    if (live) {
        ex = m8; // 00eac
        if (ex) v12 = v35; // 00eb0
        if (ex) v44 = v37; // 00eb4
        if (ex) v35 = 0x0u; // 00eb8
    }
    live = live || j_00ebc; // 00ebc
    if (live) {
        ex = m22; // 00ebc
        if (ex) v13 = 0x0u; // 00ec0
    }
    live = live || j_00ec4; // 00ec4
    if (live) {
        ex = m20 && (!ex); scc = ex; // 00ec4
        j_00f74 = j_00f74 || (!ex); live = !(!ex); // 00ec8
    }
    if (live) {
        if (ex) v13 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v40))); // 00ed0
        vcc = ex && (0x0u != v15); // 00ed8
        if (ex) v12 = 0x10u | v12; // 00edc
        if (ex) v39 = 0x0u; // 00ee0
        m0 = ex; // 00ee4
        if (ex) v14 = uint(asfloat(v13)); // 00ee8
        if (ex) v13 = vcc ? v37 : 0x0u; // 00eec
        if (ex) v14 = (v14 & 0x80u) | v15; // 00ef0
        ex = ex && (0x0u != v14); // 00efc
        if (ex) v14 = asuint(mul_legacy(asfloat(0x437f0000u), asfloat(v18))); // 00f00
        if (ex) v14 = uint(asfloat(v14)); // 00f08
        if (ex) v39 = bfe_u32(v14, 0x6u, 0x1u); // 00f0c
        ex = m0; // 00f14
        if (ex) v44 = 0x0u; // 00f18
        { bool _t = vcc; m0 = ex; ex = ex && _t; scc = ex; } // 00f1c
        j_00f68 = j_00f68 || (!ex); live = !(!ex); // 00f20
    }
    if (live) {
        if (ex) v14 = asuint(fsub(asfloat(v38), asfloat(v7))); // 00f24
        if (ex) v23 = asuint(fsub(asfloat(v23), asfloat(v6))); // 00f28
        if (ex) v20 = asuint(fsub(asfloat(v20), asfloat(v5))); // 00f2c
        if (ex) v44 = v37; // 00f30
        if (ex) v14 = asuint(fmad(asfloat(v13), asfloat(v14), asfloat(v7))); // 00f34
        if (ex) v18 = asuint(fmad(asfloat(v13), asfloat(v23), asfloat(v6))); // 00f3c
        if (ex) v13 = asuint(fmad(asfloat(v13), asfloat(v20), asfloat(v5))); // 00f44
        if (ex) v23 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 00f4c
        if (ex) v23 = asuint(fmad(asfloat(v18), asfloat(v18), asfloat(v23))); // 00f50
        if (ex) v23 = asuint(fmad(asfloat(v13), asfloat(v13), asfloat(v23))); // 00f54
        if (ex) v20 = asuint(rsq_(asfloat(v23))); // 00f58
        if (ex) v23 = asuint(mul_legacy(asfloat(v20), asfloat(v18))); // 00f5c
        if (ex) v38 = asuint(mul_legacy(asfloat(v20), asfloat(v14))); // 00f60
        if (ex) v20 = asuint(mul_legacy(asfloat(v20), asfloat(v13))); // 00f64
    }
    live = live || j_00f68; // 00f68
    if (live) {
        ex = m0; // 00f68
        if (ex) v35 = 0x0u; // 00f6c
        if (ex) v13 = v43; // 00f70
    }
    live = live || j_00f74; // 00f74
    if (live) {
        ex = m20; // 00f74
        if (ex) v14 = (v12 & 0x400u) | v15; // 00f78
        m0 = ex && (0x0u != v39); // 00f84
        vcc = ex && (0x0u != v14); // 00f8c
        m0 = vcc && m0; scc = m0; // 00f90
        { bool _t = m0; m0 = ex; ex = ex && _t; scc = ex; } // 00f94
        j_00fd0 = j_00fd0 || (!ex); live = !(!ex); // 00f98
    }
    if (live) {
        if (ex) v14 = asuint(fsub(asfloat(v38), asfloat(v7))); // 00f9c
        if (ex) v15 = asuint(fsub(asfloat(v23), asfloat(v6))); // 00fa0
        if (ex) v7 = asuint(fmad(asfloat(v44), asfloat(v14), asfloat(v7))); // 00fa4
        if (ex) v14 = asuint(fsub(asfloat(v20), asfloat(v5))); // 00fa8
        if (ex) v6 = asuint(fmad(asfloat(v44), asfloat(v15), asfloat(v6))); // 00fac
        if (ex) v15 = asuint(mul_legacy(asfloat(v7), asfloat(v7))); // 00fb0
        if (ex) v5 = asuint(fmad(asfloat(v44), asfloat(v14), asfloat(v5))); // 00fb4
        if (ex) v15 = asuint(fmad(asfloat(v6), asfloat(v6), asfloat(v15))); // 00fb8
        if (ex) v15 = asuint(fmad(asfloat(v5), asfloat(v5), asfloat(v15))); // 00fbc
        if (ex) v20 = asuint(rsq_(asfloat(v15))); // 00fc0
        if (ex) v6 = asuint(mul_legacy(asfloat(v20), asfloat(v6))); // 00fc4
        if (ex) v7 = asuint(mul_legacy(asfloat(v20), asfloat(v7))); // 00fc8
        if (ex) v5 = asuint(mul_legacy(asfloat(v20), asfloat(v5))); // 00fcc
    }
    live = live || j_00fd0; // 00fd0
    if (live) {
        ex = m26; // 00fd0
        if (ex) v39 = v13; // 00fd4
    }
    live = live || j_00fd8; // 00fd8
    if (live) {
        ex = m24; // 00fd8
        if (ex) v13 = 0x0u; // 00fdc
        if (ex) v23 = 0x7u & v8; // 00fe0
        if (ex) v18 = 0x0u; // 00fe4
        m64 = ex; // 00fe8
        if (ex) v14 = v13; // 00fec
        if (ex) v15 = v13; // 00ff0
        if (ex) v20 = v13; // 00ff4
        ex = ex && (0x7u != v23); // 00ff8
        j_09be4 = j_09be4 || (!ex); live = !(!ex); // 00ffc
    }
    if (live) {
        if (ex) v13 = 0x490u & v12; // 01008
        is_path_b = (v13 != 0u); // 01014
        if (ex && !is_path_b) { // Path A NdotL+0.01 >= 0 early-out (0101c..0106c)
            v18 = 0u;
            { uint2 _w = raw_const(e_1_0, sh_1_0, 272); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o); s0 = _q0.x; s1 = _q0.y; s2 = _q0.z; s3 = _q0.w; }
            v13 = asuint(mul_legacy(asfloat(s1), asfloat(v7)));
            v15 = asuint(fmad(asfloat(v6), fneg(asfloat(s0)), fneg(asfloat(v13))));
            v13 = 0u; v14 = 0u; v20 = 0u;
            v15 = asuint(fmad(fneg(asfloat(v5)), asfloat(s2), asfloat(v15)));
            v37 = asuint(fadd(asfloat(0x3c23d70au), asfloat(v15)));
            v15 = 0u;
            ex = (0.0f <= asfloat(v37));
        }
        j_09be4 = j_09be4 || (!ex); live = !(!ex); // 0106c unified
    }
    if (live) {
        if (ex) { float4 _t = tex(list_word(0u, 0x4a0u)).Load(int3(uint2(v22, v21), 0)); v15 = asuint(_t.x); } // 0107c
        if (ex) v14 = v12 >> (0x6u & 31u); // 0109c
        vcc = ex && (0.0f == asfloat(v36)); // 010a0
        if (ex) v20 = 0x3f800000u; // 010a4
        if (ex) v14 = 0x1u & v14; // 010a8
        m0 = ex && (0x1u == v14); // 010b0
        vcc = vcc && m0; scc = vcc; // 010b8
        { uint2 _w = raw_const(e_1_80, sh_1_80, 8u); s2 = view_dword(_w, 0u); } // 010c0
        { uint4 _q0 = cb128_rows[s128 + 3u]; s56 = _q0.x; s57 = _q0.y; s58 = _q0.z; s59 = _q0.w; } // 010c8 (dcb128)
        { s20 = cb128_rows[s128 + 17u][2]; } // 010d0 (dcb128)
        s3 = s20 >> (0x1u & 31u); scc = (s3 != 0u); // 010dc
        s3 = 0x1u & s3; scc = (s3 != 0u); // 010e0
        scc = (s3 == 0x1u); // 010e4
        m78 = scc ? ex : false; // 010e8
        if (ex) v13 = asuint(fsub(asfloat(v25), asfloat(v15))); // 010f0
        if (ex) v13 = asuint(rcp_(asfloat(v13))); // 010f4
        if (ex) v13 = asuint(mul_legacy(asfloat(s2), asfloat(v13))); // 010f8
        if (ex) v25 = vcc ? v13 : v2; // 010fc
        vcc = ex && (!m72); scc = vcc; // 01100
        if (ex) v40 = asuint(fmad(asfloat(v25), asfloat(v28), asfloat(s56))); // 01104
        if (ex) v41 = asuint(fmad(asfloat(v25), asfloat(v26), asfloat(s57))); // 0110c
        if (ex) v42 = asuint(fmad(asfloat(v25), asfloat(v27), asfloat(s58))); // 01114
        j_01250 = j_01250 || (!vcc); live = !(!vcc); // 0111c
    }
    if (live) {
        if (ex) v13 = 0x0u; // 01130
        if (ex) v37 = 0x3f800000u; // 01134
        { uint2 _w = raw_const_t(0u, 0x120u, 580u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint2 _q0 = _b.Load2(_o + 0u); s16 = _q0.x; s17 = _q0.y; } // 0113c
        { uint2 _w = cbv_at(e_1_e0, 528u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s8 = _q0.x; s9 = _q0.y; s10 = _q0.z; s11 = _q0.w; uint4 _q4 = _b.Load4(_o + 16u); s12 = _q4.x; s13 = _q4.y; s14 = _q4.z; s15 = _q4.w; } // 01144
        { uint2 _w = cbv_at(e_1_e0, 560u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s0 = _q0.x; s1 = _q0.y; s2 = _q0.z; s3 = _q0.w; } // 0114c
        if (ex) v20 = asuint(mul_legacy(asfloat(s8), asfloat(v40))); // 01158
        if (ex) v15 = asuint(mul_legacy(asfloat(s12), asfloat(v40))); // 0115c
        if (ex) v18 = asuint(mul_legacy(asfloat(s0), asfloat(v40))); // 01160
        if (ex) v20 = asuint(fmad(asfloat(s9), asfloat(v41), asfloat(v20))); // 01164
        if (ex) v15 = asuint(fmad(asfloat(s13), asfloat(v41), asfloat(v15))); // 01168
        if (ex) v18 = asuint(fmad(asfloat(s1), asfloat(v41), asfloat(v18))); // 0116c
        if (ex) v20 = asuint(fmad(asfloat(s10), asfloat(v42), asfloat(v20))); // 01170
        if (ex) v15 = asuint(fmad(asfloat(s14), asfloat(v42), asfloat(v15))); // 01174
        if (ex) v18 = asuint(fmad(asfloat(s2), asfloat(v42), asfloat(v18))); // 01178
        if (ex) v20 = asuint(fadd(asfloat(s11), asfloat(v20))); // 0117c
        if (ex) v36 = asuint(fadd(asfloat(s15), asfloat(v15))); // 01180
        if (ex) v18 = asuint(fadd(asfloat(s3), asfloat(v18))); // 01184
        if (ex) v14 = asuint(fmad(asfloat(v20), 2.0f, -1.0f)); // 01188
        if (ex) v15 = asuint(fmad(asfloat(v36), 2.0f, -1.0f)); // 01190
        m0 = ex && (abs(asfloat(v14)) <= 1.0f); // 0119c
        m2 = ex && (abs(asfloat(v15)) <= 1.0f); // 011a4
        if (ex) v38 = 0x7fffffffu & v14; // 011ac
        if (ex) v43 = 0x7fffffffu & v15; // 011b4
        if (ex) v14 = v13; // 011bc
        if (ex) v15 = v13; // 011c0
        m0 = m0 && m2; scc = m0; // 011c4
        { bool _t = m0; m18 = ex; ex = ex && _t; scc = ex; } // 011c8
        j_0121c = j_0121c || (!ex); live = !(!ex); // 011cc
    }
    if (live) {
        if (ex) v13 = 0x3f800000u; // 011d8
        s0 = 0x92u; // 011dc
        s1 = 0xc00000u; // 011e0
        s2 = 0x14500000u; // 011e8
        s3 = 0x0u; // 011f0
        if (ex) { float4 _t = tex(list_word(0u, 0x4e0u)).SampleLevel(samp_1, float2(asfloat(v20), asfloat(v36)), asfloat(v13)); v13 = asuint(_t.x); v14 = asuint(_t.y); v15 = asuint(_t.z); } // 011f8
        if (ex) v20 = asuint(vmax(asfloat(v38), asfloat(v43))); // 01204
        if (ex) v20 = asuint(fadd(asfloat(0xbf666666u), asfloat(v20))); // 01208
        if (ex) v37 = asuint(saturate(mul_legacy(asfloat(0x41200000u), asfloat(v20)))); // 01210
    }
    live = live || j_0121c; // 0121c
    if (live) {
        ex = m18; // 0121c
        if (ex) v13 = asuint(fmad(asfloat(v14), asfloat(v18), fneg(asfloat(v13)))); // 01224
        if (ex) v13 = asuint(vmax(0.0f, asfloat(v13))); // 0122c
        if (ex) v13 = asuint(vmin(asfloat(v15), asfloat(v13))); // 01230
        if (ex) v13 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v13))); // 01234
        if (ex) v13 = asuint(exp2_(asfloat(v13))); // 0123c
        if (ex) v20 = asuint(saturate(fadd(asfloat(v13), asfloat(s17)))); // 01240
        if (ex) v15 = asuint(fsub(asfloat(s16), asfloat(v20))); // 01248
        if (ex) v20 = asuint(fmad(asfloat(v15), asfloat(v37), asfloat(v20))); // 0124c
    }
    live = live || j_01250; // 01250
    if (live) {
        s69 = s20 & 0x2u; scc = (s69 != 0u); // 01250
        if (ex) v37 = asuint(int(asfloat(v24))); // 01264
        if (ex) v38 = asuint(int(asfloat(v30))); // 01268
        if (ex) v14 = 0x0u; // 0126c
        if (ex) v18 = asuint(mul_legacy(asfloat(v25), asfloat(v32))); // 01278
        if (ex) v13 = 0x3fu & v37; // 0127c
        if (ex) v15 = 0x3fu & v38; // 01280
        m0 = ex && (0.0f < asfloat(v39)); // 01284
        vcc = ex && (0x0u == v23); // 0128c
        if (ex) v39 = asuint(mul_legacy(asfloat(v25), asfloat(v33))); // 01290
        if (ex) v34 = asuint(mul_legacy(asfloat(v25), asfloat(v34))); // 01294
        { uint2 _w = raw_const(e_0_140, sh_0_140, 1520u); s58 = view_dword(_w, 0u); } // 0129c
        if (ex) { float4 _t = tex_array(list_word(0u, 0x5e0u)).Load(int4(uint3(v13, v15, v14), 0)); v13 = asuint(_t.x); } // 012a4
        s2 = s58 & 0x3fu; scc = (s2 != 0u); // 012b4
        if (ex) v15 = asuint(float(s2 & 255u)); // 012b8
        { uint2 _w = cbv_at(e_1_e0, 136u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint2 _q0 = _b.Load2(_o + 0u); s56 = _q0.x; s57 = _q0.y; } // 012bc
        { uint2 _w = cbv_at(e_1_e0, 452u); s2 = view_dword(_w, 0u); } // 012c4
        scc = (s2 != 0x0u); // 012d0
        m84 = scc ? ex : false; // 012d4
        scc = (s56 != 0x0u); // 012d8
        m82 = scc ? ex : false; // 012dc
        m2 = vcc && m0; scc = m2; // 012e0
        if (ex) v13 = asuint(fmad(asfloat(0x3f1e377au), asfloat(v15), asfloat(v13))); // 012e8
        if (ex) v24 = asuint(fract_(asfloat(v13))); // 012f0
        if (ex) v13 = asuint(trunc_(asfloat(v24))); // 012f4
        if (ex) v13 = asuint(fsub(asfloat(v24), asfloat(v13))); // 012f8
        if (ex) v36 = asuint(sin_turns(asfloat(v13))); // 012fc
        if (ex) v32 = asuint(cos_turns(asfloat(v13))); // 01300
        if (ex) v13 = v14; // 01304
        { bool _t = m2; m2 = ex; ex = ex && _t; scc = ex; } // 01308
        j_01360 = j_01360 || (!ex); live = !(!ex); // 0130c
    }
    if (live) {
        if (ex) { uint2 _w = raw_at_t(0u, 0x260u, (v31 * 48u + 0x0u + 12u)); v13 = view_dword(_w, 0u); } // 01324
        if (ex) v13 = v13 >> (0x10u & 31u); // 01330
        if (ex) { uint2 _w = raw_at_t(0u, 0x60u, (v13 * 32u + 0x0u + 24u)); v13 = view_dword(_w, 0u); } // 01334
        if (ex) v14 = 0x300000u & v13; // 01340
        if (ex) v13 = bfe_u32(v13, 0x14u, 0x1u); // 01348
        vcc = ex && (0x200000u == v14); // 01350
        if (ex) v14 = vcc ? 0x1u : 0x0u; // 01358
    }
    live = live || j_01360; // 01360
    if (live) {
        ex = m2; // 01360
        m2 = ex && (0x0u != v13); // 0136c
        if (ex) v30 = 0x0u; // 01374
        if (ex) v13 = 0x3f800000u; // 01378
        { uint2 _w = cbv_at(e_1_e0, 60u); s8 = view_dword(_w, 0u); } // 01380
        scc = (s8 != 0x0u); // 0138c
        j_025a4 = j_025a4 || (!scc); live = !(!scc); // 01390
    }
    if (live) {
        if (ex) v13 = asuint(mul_legacy(asfloat(v7), asfloat(v26))); // 0139c
        if (ex) v15 = asuint(mul_legacy(asfloat(s88), 0.5f)); // 013a0
        if (ex) v26 = asuint(mul_legacy(asfloat(s88), -0.5f)); // 013a8
        vcc = ex && (0x6u != v29); // 013b0
        if (ex) v30 = asuint(fmad(fneg(asfloat(s67)), asfloat(v24), 0.5f)); // 013b4
        if (ex) v13 = asuint(fmad(asfloat(v6), fneg(asfloat(v28)), fneg(asfloat(v13)))); // 013bc
        m14 = ex && (0x0u != v14); // 013c4
        if (ex) v13 = asuint(fmad(fneg(asfloat(v5)), asfloat(v27), asfloat(v13))); // 013cc
        if (ex) v27 = asuint(fmul(vmin(abs(asfloat(v35)), asfloat(v15)), 0.5f)); // 013d4
        if (ex) v13 = asuint(mul_legacy(asfloat(v13), asfloat(v35))); // 013dc
        if (ex) v29 = vcc ? v27 : 0x0u; // 013e0
        vcc = ex && m84; scc = vcc; // 013e4
        { uint2 _w = cbv_at(e_1_e0, 80u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s44 = _q0.x; s45 = _q0.y; s46 = _q0.z; s47 = _q0.w; uint4 _q4 = _b.Load4(_o + 16u); s48 = _q4.x; s49 = _q4.y; s50 = _q4.z; s51 = _q4.w; } // 013ec
        { uint2 _w = cbv_at(e_1_e0, 336u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s60 = _q0.x; s61 = _q0.y; s62 = _q0.z; s63 = _q0.w; } // 013f4
        { uint2 _w = cbv_at(e_1_e0, 144u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s16 = _q0.x; s17 = _q0.y; s18 = _q0.z; s19 = _q0.w; uint4 _q4 = _b.Load4(_o + 16u); s20 = _q4.x; s21 = _q4.y; s22 = _q4.z; s23 = _q4.w; uint4 _q8 = _b.Load4(_o + 32u); s24 = _q8.x; s25 = _q8.y; s26 = _q8.z; s27 = _q8.w; uint4 _q12 = _b.Load4(_o + 48u); s28 = _q12.x; s29 = _q12.y; s30 = _q12.z; s31 = _q12.w; } // 013fc
        { uint2 _w = cbv_at(e_1_e0, 208u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s32 = _q0.x; s33 = _q0.y; s34 = _q0.z; s35 = _q0.w; uint4 _q4 = _b.Load4(_o + 16u); s36 = _q4.x; s37 = _q4.y; s38 = _q4.z; s39 = _q4.w; uint4 _q8 = _b.Load4(_o + 32u); s40 = _q8.x; s41 = _q8.y; s42 = _q8.z; s43 = _q8.w; uint4 _q12 = _b.Load4(_o + 48u); s44 = _q12.x; s45 = _q12.y; s46 = _q12.z; s47 = _q12.w; } // 01408
        if (ex) v15 = asuint(med3_f32(asfloat(v13), asfloat(v26), asfloat(v15))); // 01410
        if (ex) v29 = asuint(fmad(asfloat(0x3fc00000u), abs(asfloat(v15)), asfloat(v29))); // 01418
        if (ex) v28 = s48; // 01424
        if (ex) v33 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(s63))); // 01428
        if (ex) v14 = asuint(fmad(asfloat(s48), fneg(asfloat(s62)), asfloat(v30))); // 01434
        if (ex) v26 = asuint(fmad(asfloat(s16), asfloat(v18), asfloat(s32))); // 01440
        if (ex) v27 = asuint(fmad(asfloat(s17), asfloat(v39), asfloat(s33))); // 01448
        if (ex) v15 = asuint(fmad(asfloat(s49), fneg(asfloat(s62)), asfloat(v30))); // 01450
        if (ex) v35 = asuint(fmad(asfloat(s50), fneg(asfloat(s62)), asfloat(v30))); // 01458
        if (ex) v30 = asuint(fmad(asfloat(s18), asfloat(v34), asfloat(s34))); // 01460
        if (ex) v13 = asuint(vmax(abs(asfloat(v26)), abs(asfloat(v27)))); // 01468
        j_01494 = j_01494 || (!vcc); live = !(!vcc); // 01470
    }
    if (live) {
        if (ex) v31 = asuint(fadd(-0.5f, asfloat(v30))); // 01474
        if (ex) v31 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v31)))); // 01478
        if (ex) v31 = asuint(vmax(0.0f, asfloat(v31))); // 01484
        if (ex) v31 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v31))); // 01488
        if (ex) v13 = asuint(vmax(asfloat(v31), asfloat(v13))); // 01490
    }
    live = live || j_01494; // 01494
    if (live) {
        if (ex) v43 = 0x8u; // 01494
        m12 = ex; // 01498
        ex = ex && (asfloat(v13) < asfloat(v14)); // 0149c
        j_01518 = j_01518 || (!ex); live = !(!ex); // 014a0
    }
    if (live) {
        if (ex) v14 = 0xffffffffu; // 014ac
        { uint2 _w = raw_const(e_0_140, sh_0_140, 1324u); s8 = view_dword(_w, 0u); } // 014b4
        scc = (s8 != 0x3f800000u); // 014c0
        j_0150c = j_0150c || (!scc); live = !(!scc); // 014c4
    }
    if (live) {
        if (ex) v14 = uint(asfloat(s68)); // 014c8
        if (ex) v14 = v14 * v38; // 014d4
        if (ex) v14 = v14 + v37; // 014dc
        if (ex) v31 = v14 >> (0x5u & 31u); // 014e0
        if (ex) v14 = 0x1u << (v14 & 31u); // 014e4
        if (ex) { uint2 _w = raw_at_t(0u, 0x220u, (v31 * 4u + 0x0u + 0u)); v31 = view_dword(_w, 0u); } // 014f0
        if (ex) v14 = v14 & v31; // 014fc
        vcc = ex && (0x0u != v14); // 01500
        if (ex) v14 = vcc ? 0xffffffffu : 0x0u; // 01504
    }
    live = live || j_0150c; // 0150c
    if (live) {
        vcc = ex && (0xffffffffu == v14); // 0150c
        if (ex) v43 = vcc ? 0x9u : 0x8u; // 01510
    }
    live = live || j_01518; // 01518
    if (live) {
        ex = m12; // 01518
        if (ex) v45 = asuint(fmad(asfloat(s20), asfloat(v18), asfloat(s36))); // 0151c
        if (ex) v46 = asuint(fmad(asfloat(s21), asfloat(v39), asfloat(s37))); // 01524
        if (ex) v31 = asuint(fmad(asfloat(s22), asfloat(v34), asfloat(s38))); // 0152c
        vcc = ex && m84; scc = vcc; // 01534
        if (ex) v14 = asuint(vmax(abs(asfloat(v45)), abs(asfloat(v46)))); // 01538
        j_01564 = j_01564 || (!vcc); live = !(!vcc); // 01540
    }
    if (live) {
        if (ex) v44 = asuint(fadd(-0.5f, asfloat(v31))); // 01544
        if (ex) v44 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v44)))); // 01548
        if (ex) v44 = asuint(vmax(0.0f, asfloat(v44))); // 01554
        if (ex) v44 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v44))); // 01558
        if (ex) v14 = asuint(vmax(asfloat(v44), asfloat(v14))); // 01560
    }
    live = live || j_01564; // 01564
    if (live) {
        if (ex) v48 = asuint(fmad(asfloat(s25), asfloat(v39), asfloat(s41))); // 01564
        if (ex) v47 = asuint(fmad(asfloat(s24), asfloat(v18), asfloat(s40))); // 0156c
        vcc = ex && (asfloat(v14) < asfloat(v15)); // 01574
        if (ex) v44 = 0x2u | v43; // 01578
        if (ex) v15 = asuint(vmax(abs(asfloat(v47)), abs(asfloat(v48)))); // 0157c
        if (ex) v50 = vcc ? v44 : v43; // 01584
        if (ex) v43 = asuint(fmad(asfloat(s26), asfloat(v34), asfloat(s42))); // 01588
        vcc = ex && m84; scc = vcc; // 01590
        j_015b8 = j_015b8 || (!vcc); live = !(!vcc); // 01594
    }
    if (live) {
        if (ex) v44 = asuint(fadd(-0.5f, asfloat(v43))); // 01598
        if (ex) v44 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v44)))); // 0159c
        if (ex) v44 = asuint(vmax(0.0f, asfloat(v44))); // 015a8
        if (ex) v44 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v44))); // 015ac
        if (ex) v15 = asuint(vmax(asfloat(v44), asfloat(v15))); // 015b4
    }
    live = live || j_015b8; // 015b8
    if (live) {
        if (ex) v44 = s46; // 015b8
        if (ex) v49 = asuint(fmad(asfloat(s29), asfloat(v39), asfloat(s45))); // 015bc
        if (ex) v39 = asuint(fmad(asfloat(s28), asfloat(v18), asfloat(s44))); // 015c4
        if (ex) v51 = 0x4u | v50; // 015cc
        vcc = ex && (asfloat(v15) < asfloat(v35)); // 015d0
        if (ex) v44 = asuint(fmad(asfloat(s30), asfloat(v34), asfloat(v44))); // 015d4
        if (ex) v18 = asuint(vmax(abs(asfloat(v39)), abs(asfloat(v49)))); // 015d8
        if (ex) v35 = vcc ? v51 : v50; // 015e0
        vcc = ex && m84; scc = vcc; // 015e4
        j_0160c = j_0160c || (!vcc); live = !(!vcc); // 015e8
    }
    if (live) {
        if (ex) v34 = asuint(fadd(-0.5f, asfloat(v44))); // 015ec
        if (ex) v34 = asuint(fadd(asfloat(0xbecccccdu), abs(asfloat(v34)))); // 015f0
        if (ex) v34 = asuint(vmax(0.0f, asfloat(v34))); // 015fc
        if (ex) v34 = asuint(mul_legacy(asfloat(0x40a00001u), asfloat(v34))); // 01600
        if (ex) v18 = asuint(vmax(asfloat(v34), asfloat(v18))); // 01608
    }
    live = live || j_0160c; // 0160c
    if (live) {
        if (ex) v50 = firstbitlow(v35); // 0160c
        s43 = 0x0u; // 01628
        vcc = ex && (0x1u == v50); // 0162c
        m12 = ex && (0x2u == v50); // 01630
        if (ex) v34 = asuint(float(int(v50))); // 01638
        m10 = ex && (0x3u == v50); // 0163c
        s42 = 0x14500000u; // 01644
        if (ex) v27 = vcc ? v46 : v27; // 0164c
        if (ex) v26 = vcc ? v45 : v26; // 01650
        if (ex) v35 = asuint(fadd(0.5f, asfloat(v34))); // 01654
        s41 = 0xc00000u; // 01658
        s40 = 0x92u; // 01660
        if (ex) v27 = m12 ? v48 : v27; // 01664
        if (ex) v26 = m12 ? v47 : v26; // 0166c
        if (ex) v48 = asuint(fadd(asfloat(0xc20c0000u), asfloat(v25))); // 01674
        if (ex) v34 = asuint(fadd(asfloat(v34), asfloat(v34))); // 0167c
        if (ex) v52 = asuint(rcp_(asfloat(s60))); // 01680
        if (ex) v27 = m10 ? v49 : v27; // 01684
        if (ex) v26 = m10 ? v39 : v26; // 0168c
        if (ex) v48 = asuint(saturate(mul_legacy(asfloat(0xbd4ccccdu), asfloat(v48)))); // 01694
        if (ex) v30 = vcc ? v31 : v30; // 016a0
        if (ex) v27 = asuint(fadd(asfloat(v35), asfloat(v27))); // 016a4
        if (ex) v26 = asuint(fadd(0.5f, asfloat(v26))); // 016a8
        if (ex) v35 = 0x9u + v50; // 016ac
        if (ex) v34 = asuint(fmad(asfloat(v34), asfloat(v48), 1.0f)); // 016b0
        if (ex) v30 = m12 ? v43 : v30; // 016b8
        if (ex) v27 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v27))); // 016c0
        if (ex) { uint2 _w = cbv_at_index(e_1_e0, (v35 * 16u + 0x0u + 8u)); v35 = view_dword(_w, 0u); } // 016cc
        if (ex) v31 = asuint(rcp_(asfloat(v34))); // 016d4
        if (ex) v30 = m10 ? v44 : v30; // 016d8
        if (ex) { float4 _t = tex(e_0_3e0).SampleLevel(samp_1, float2(asfloat(v26), asfloat(v27)), 0.0f); v45 = asuint(_t.x); v46 = asuint(_t.y); v47 = asuint(_t.z); } // 016e0
        { uint2 _w = raw_const(e_1_0, sh_1_0, 272u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s16 = _q0.x; s17 = _q0.y; s18 = _q0.z; s19 = _q0.w; } // 016f8
        if (ex) v44 = asuint(mul_legacy(asfloat(v31), asfloat(v29))); // 01700
        { s32 = cb128_rows[s128 + 18u][1]; } // 01708 (dcb128)
        { uint2 _w = cbv_at(e_1_e0, 272u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s20 = _q0.x; s21 = _q0.y; s22 = _q0.z; s23 = _q0.w; uint4 _q4 = _b.Load4(_o + 16u); s24 = _q4.x; s25 = _q4.y; s26 = _q4.z; s27 = _q4.w; } // 01710
        { uint2 _w = cbv_at(e_1_e0, 304u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s28 = _q0.x; s29 = _q0.y; s30 = _q0.z; s31 = _q0.w; } // 01718
        if (ex) v39 = asuint(mul_legacy(asfloat(s17), asfloat(v7))); // 01720
        if (ex) v39 = asuint(fmad(asfloat(s16), asfloat(v6), asfloat(v39))); // 01724
        if (ex) v39 = asuint(fmad(asfloat(s18), asfloat(v5), asfloat(v39))); // 01728
        if (ex) v49 = s25; // 01730
        if (ex) v51 = s21; // 01734
        if (ex) v49 = vcc ? v49 : s24; // 01738
        if (ex) v48 = vcc ? v51 : s20; // 0173c
        if (ex) v51 = s29; // 01740
        if (ex) v34 = vcc ? v51 : s28; // 01744
        if (ex) v43 = m12 ? s30 : v34; // 01748
        if (ex) v31 = m10 ? s31 : v43; // 01750
        if (ex) v43 = v24; // 01758
        if (ex) v30 = asuint(fmad(fneg(asfloat(v44)), asfloat(v35), asfloat(v30))); // 01760
        m8 = ex && (1.0f == asfloat(v46)); // 0176c
        m16 = ex && (1.0f == asfloat(v45)); // 01774
        if (ex) v45 = m12 ? s26 : v49; // 0177c
        if (ex) v46 = m12 ? s22 : v48; // 01784
        if (ex) v48 = asuint(saturate(fadd(asfloat(v39), 1.0f))); // 0178c
        m18 = ex && (1.0f == asfloat(v47)); // 01794
        m8 = m16 && m8; scc = m8; // 0179c
        if (ex) v45 = m10 ? s27 : v45; // 017a0
        if (ex) v34 = m10 ? s23 : v46; // 017a8
        if (ex) v46 = asuint(mul_legacy(asfloat(v48), asfloat(v52))); // 017b0
        m8 = m18 && m8; scc = m8; // 017b4
        m16 = m8 && ex; scc = m16; // 017b8
        m8 = ex && (0.0f < asfloat(v39)); // 017bc
        m16 = (m16 != ex); scc = m16; // 017c4
        if (ex) v45 = asuint(fmad(asfloat(v46), asfloat(v45), asfloat(v34))); // 017c8
    }
    // Unified Console Wave64 ballot @ 017d0 (Path A: 0..3, Path B: 4..7)
    if (live && m16) wave_flags[0u + (is_path_b ? 4u : 0u) + (gi >> 6u)] = 1u;
    GroupMemoryBarrierWithGroupSync();
    if (live) {
        scc = (wave_flags[0u + (is_path_b ? 4u : 0u) + (gi >> 6u)] != 0u); s16 = scc ? 1u : 0u; // 017d0
        s18 = scc ? 0x0u : 0x1u; // 017d4
        m16 = ex && (0x0u == v50); // 017d8
        scc = (s32 != 0x0u); // 017e0
        if (ex) v29 = v34; // 017e4
        if (ex) v31 = asuint(vmin(asfloat(v45), asfloat(v31))); // 017e8
        m42 = ex && (s18 != 0x0u); // 017ec
        m40 = scc ? ex : false; // 017f4
        m14 = m14 && m8; scc = m14; // 017f8
        m14 = m16 && m14; scc = m14; // 017fc
        { bool _t = m14; m14 = ex; ex = ex && _t; scc = ex; } // 01800
        if (ex) v29 = asuint(fsub(1.0f, abs(asfloat(v39)))); // 01804
        if (ex) v29 = asuint(fmad(asfloat(0x40e00000u), asfloat(v29), 2.0f)); // 0180c
        if (ex) v43 = asuint(fadd(asfloat(v29), asfloat(v24))); // 01818
        if (ex) v29 = asuint(mul_legacy(asfloat(v29), asfloat(v34))); // 0181c
        ex = m14; // 01820
        if (ex) v29 = asuint(fsub(asfloat(v30), asfloat(v29))); // 01834
        if (ex) v30 = asuint(fsub(1.0f, asfloat(v20))); // 01838
        if (ex) v29 = asuint(fmad(fneg(asfloat(v31)), asfloat(v43), asfloat(v29))); // 0183c
        if (ex) v30 = asuint(saturate(mul_legacy(asfloat(0x3faaaaabu), asfloat(v30)))); // 01844
        { uint4 _q0 = cb129_rows[s129 + 12u]; s16 = _q0.x; s17 = _q0.y; s18 = _q0.z; s19 = _q0.w; } // 01854 (dcb129)
        { s44 = cb130_rows[s130 + 115u][3]; } // 0185c (dcb130)
        { uint4 _q0 = cb130_rows[s130 + 116u]; s28 = _q0.x; s29 = _q0.y; s30 = _q0.z; s31 = _q0.w; } // 01864 (dcb130)
        if (ex) v31 = asuint(fsub(asfloat(v42), asfloat(s18))); // 01870
        s18 = s44 & 0x3u; scc = (s18 != 0u); // 01874
        scc = (s18 != 0x0u); // 01878
        m14 = ex && (asfloat(s31) > asfloat(v31)); // 0187c
        m18 = scc ? ex : false; // 01884
        m14 = m14 && m18; scc = m14; // 01888
        { bool _t = m14; m14 = ex; ex = ex && _t; scc = ex; } // 0188c
        j_01b64 = j_01b64 || (!ex); live = !(!ex); // 01890
    }
    if (live) {
        if (ex) v42 = s30; // 0189c
        if (ex) v44 = s29; // 018a0
        if (ex) v46 = s28; // 018a4
        s18 = s44 & 0x8u; scc = (s18 != 0u); // 018a8
        scc = (s18 != 0x0u); // 018ac
        { uint4 _q0 = cb130_rows[s130 + 115u]; s32 = _q0.x; s33 = _q0.y; s34 = _q0.z; s35 = _q0.w; } // 018b4 (dcb130)
        if (ex) v39 = s34; // 018c0
        if (ex) v43 = s33; // 018c4
        if (ex) v45 = s32; // 018c8
        j_01a88 = j_01a88 || (!scc); live = !(!scc); // 018cc
    }
    if (live) {
        if (ex) v43 = asuint(fsub(asfloat(v40), asfloat(s16))); // 018d0
        if (ex) v44 = asuint(fsub(asfloat(v41), asfloat(s17))); // 018d4
        s92 = 0x92u; // 018e0
        s93 = 0xc00000u; // 018e4
        s94 = 0x14500000u; // 018ec
        s95 = 0x0u; // 018f4
        { uint4 _q0 = cb133_rows[s133 + 0u]; s16 = _q0.x; s17 = _q0.y; s18 = _q0.z; s19 = _q0.w; uint4 _q4 = cb133_rows[s133 + 1u]; s20 = _q4.x; s21 = _q4.y; s22 = _q4.z; s23 = _q4.w; } // 018fc (dcb133)
        if (ex) v41 = asuint(mul_legacy(asfloat(s22), 0.5f)); // 01908
        if (ex) v42 = asuint(mul_legacy(asfloat(s23), 0.5f)); // 01910
        if (ex) v45 = asuint(fmad(-0.5f, asfloat(s22), asfloat(v43))); // 01918
        if (ex) v46 = asuint(fmad(-0.5f, asfloat(s23), asfloat(v44))); // 01920
        if (ex) v39 = asuint(rcp_(asfloat(s22))); // 01928
        if (ex) v45 = asuint(fsub(asfloat(v45), asfloat(s20))); // 0192c
        if (ex) v46 = asuint(fsub(asfloat(v46), asfloat(s21))); // 01930
        if (ex) v41 = asuint(rcp_(asfloat(v41))); // 01934
        if (ex) v42 = asuint(rcp_(asfloat(v42))); // 01938
        if (ex) v41 = asuint(saturate(mul_legacy(abs(asfloat(v45)), asfloat(v41)))); // 0193c
        if (ex) v40 = asuint(rcp_(asfloat(s23))); // 01944
        if (ex) v42 = asuint(saturate(mul_legacy(abs(asfloat(v46)), asfloat(v42)))); // 01948
        if (ex) v45 = asuint(rcp_(asfloat(s18))); // 01950
        if (ex) v47 = asuint(vmax(asfloat(v41), asfloat(v42))); // 01954
        if (ex) v41 = asuint(fsub(asfloat(v43), asfloat(s20))); // 01958
        if (ex) v42 = asuint(fsub(asfloat(v44), asfloat(s21))); // 0195c
        if (ex) v43 = asuint(fsub(asfloat(v43), asfloat(s16))); // 01968
        if (ex) v46 = asuint(rcp_(asfloat(s19))); // 0196c
        if (ex) v48 = asuint(mul_legacy(asfloat(v41), asfloat(v39))); // 01970
        if (ex) v49 = asuint(fmad(fneg(asfloat(v42)), asfloat(v40), 1.0f)); // 01974
        if (ex) v44 = asuint(fsub(asfloat(v44), asfloat(s17))); // 0197c
        if (ex) v50 = asuint(mul_legacy(asfloat(v43), asfloat(v45))); // 01980
        if (ex) v47 = asuint(fadd(asfloat(0xbf4ccccdu), asfloat(v47))); // 01984
        if (ex) v51 = asuint(fmad(fneg(asfloat(v44)), asfloat(v46), 1.0f)); // 0198c
        if (ex) v47 = asuint(saturate(mul_legacy(asfloat(0x40a00001u), asfloat(v47)))); // 01994
        if (ex) v52 = asuint(vmad(-2.0f, asfloat(v47), asfloat(0x40400000u))); // 019a0
        if (ex) v47 = asuint(mul_legacy(asfloat(v47), asfloat(v47))); // 019a8
        if (ex) { float4 _t = tex(list_word(0u, 0x4c0u)).SampleLevel(samp_1, float2(asfloat(v48), asfloat(v49)), 0.0f); v39 = asuint(_t.x); v40 = asuint(_t.y); v41 = asuint(_t.z); v42 = asuint(_t.w); } // 019b0
        if (ex) v47 = asuint(mul_legacy(asfloat(v47), asfloat(v52))); // 019c8
        if (ex) { float4 _t = tex(list_word(0u, 0x380u)).SampleLevel(samp_1, float2(asfloat(v50), asfloat(v51)), 0.0f); v43 = asuint(_t.x); v44 = asuint(_t.y); v45 = asuint(_t.z); v46 = asuint(_t.w); } // 019d0
        if (ex) v43 = asuint(fsub(asfloat(v43), asfloat(v39))); // 019ec
        if (ex) v44 = asuint(fsub(asfloat(v44), asfloat(v40))); // 019f0
        if (ex) v45 = asuint(fsub(asfloat(v45), asfloat(v41))); // 019f4
        if (ex) v46 = asuint(fsub(asfloat(v46), asfloat(v42))); // 019f8
        if (ex) v52 = asuint(fmad(asfloat(v47), asfloat(v43), asfloat(v39))); // 019fc
        if (ex) v53 = asuint(fmad(asfloat(v47), asfloat(v44), asfloat(v40))); // 01a04
        if (ex) v54 = asuint(fmad(asfloat(v47), asfloat(v45), asfloat(v41))); // 01a0c
        if (ex) v55 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v42))); // 01a14
        if (ex) { float4 _t = tex(list_word(0u, 0x720u)).SampleLevel(samp_1, float2(asfloat(v48), asfloat(v49)), 0.0f); v39 = asuint(_t.x); v40 = asuint(_t.y); v41 = asuint(_t.z); v42 = asuint(_t.w); } // 01a20
        if (ex) { float4 _t = tex(list_word(0u, 0x340u)).SampleLevel(samp_1, float2(asfloat(v50), asfloat(v51)), 0.0f); v43 = asuint(_t.x); v44 = asuint(_t.y); v45 = asuint(_t.z); v46 = asuint(_t.w); } // 01a3c
        if (ex) v44 = asuint(fsub(asfloat(v44), asfloat(v40))); // 01a4c
        if (ex) v45 = asuint(fsub(asfloat(v45), asfloat(v41))); // 01a50
        if (ex) v46 = asuint(fsub(asfloat(v46), asfloat(v42))); // 01a54
        if (ex) v43 = asuint(fsub(asfloat(v43), asfloat(v39))); // 01a58
        if (ex) v40 = asuint(fmad(asfloat(v47), asfloat(v44), asfloat(v40))); // 01a5c
        if (ex) v41 = asuint(fmad(asfloat(v47), asfloat(v45), asfloat(v41))); // 01a60
        if (ex) v42 = asuint(fmad(asfloat(v47), asfloat(v46), asfloat(v42))); // 01a64
        if (ex) v48 = asuint(fmad(asfloat(v47), asfloat(v43), asfloat(v39))); // 01a68
        if (ex) v45 = asuint(mul_legacy(asfloat(v52), asfloat(v55))); // 01a70
        if (ex) v43 = asuint(mul_legacy(asfloat(v53), asfloat(v55))); // 01a74
        if (ex) v39 = asuint(mul_legacy(asfloat(v54), asfloat(v55))); // 01a78
        if (ex) v44 = asuint(mul_legacy(asfloat(v40), asfloat(v42))); // 01a7c
        if (ex) v46 = asuint(mul_legacy(asfloat(v48), asfloat(v42))); // 01a80
        if (ex) v42 = asuint(mul_legacy(asfloat(v41), asfloat(v42))); // 01a84
    }
    live = live || j_01a88; // 01a88
    if (live) {
        s16 = s44 & 0x28u; scc = (s16 != 0u); // 01a88
        scc = (s16 == 0x28u); // 01a8c
        j_01aac = j_01aac || (!scc); live = !(!scc); // 01a90
    }
    if (live) {
        if (ex) v45 = asuint(mul_legacy(asfloat(s32), asfloat(v45))); // 01a94
        if (ex) v43 = asuint(mul_legacy(asfloat(s33), asfloat(v43))); // 01a98
        if (ex) v39 = asuint(mul_legacy(asfloat(s34), asfloat(v39))); // 01a9c
        if (ex) v46 = asuint(mul_legacy(asfloat(s28), asfloat(v46))); // 01aa0
        if (ex) v44 = asuint(mul_legacy(asfloat(s29), asfloat(v44))); // 01aa4
        if (ex) v42 = asuint(mul_legacy(asfloat(s30), asfloat(v42))); // 01aa8
    }
    live = live || j_01aac; // 01aac
    if (live) {
        s16 = s44 & 0x10u; scc = (s16 != 0u); // 01aac
        scc = (s16 != 0x0u); // 01ab0
        j_01b00 = j_01b00 || (!scc); live = !(!scc); // 01ab4
    }
    if (live) {
        { uint4 _q0 = cb130_rows[s130 + 112u]; s16 = _q0.x; s17 = _q0.y; s18 = _q0.z; s19 = _q0.w; uint4 _q4 = cb130_rows[s130 + 113u]; s20 = _q4.x; s21 = _q4.y; s22 = _q4.z; s23 = _q4.w; } // 01ac4 (dcb130)
        if (ex) v40 = asuint(fsub(asfloat(s16), asfloat(v45))); // 01ad0
        if (ex) v41 = asuint(fsub(asfloat(s17), asfloat(v43))); // 01ad4
        if (ex) v47 = asuint(fsub(asfloat(s18), asfloat(v39))); // 01ad8
        if (ex) v48 = asuint(fsub(asfloat(s20), asfloat(v46))); // 01adc
        if (ex) v49 = asuint(fsub(asfloat(s21), asfloat(v44))); // 01ae0
        if (ex) v50 = asuint(fsub(asfloat(s22), asfloat(v42))); // 01ae4
        if (ex) v45 = asuint(fmad(asfloat(s19), asfloat(v40), asfloat(v45))); // 01ae8
        if (ex) v43 = asuint(fmad(asfloat(s19), asfloat(v41), asfloat(v43))); // 01aec
        if (ex) v39 = asuint(fmad(asfloat(s19), asfloat(v47), asfloat(v39))); // 01af0
        if (ex) v46 = asuint(fmad(asfloat(s19), asfloat(v48), asfloat(v46))); // 01af4
        if (ex) v44 = asuint(fmad(asfloat(s19), asfloat(v49), asfloat(v44))); // 01af8
        if (ex) v42 = asuint(fmad(asfloat(s19), asfloat(v50), asfloat(v42))); // 01afc
    }
    live = live || j_01b00; // 01b00
    if (live) {
        if (ex) v40 = asuint(vmax(asfloat(0x38d1b717u), fneg(asfloat(s66)))); // 01b08
        if (ex) v41 = asuint(vmax(asfloat(v46), asfloat(v45))); // 01b14
        if (ex) v43 = asuint(vmax(asfloat(v44), asfloat(v43))); // 01b18
        if (ex) v39 = asuint(vmax(asfloat(v42), asfloat(v39))); // 01b1c
        if (ex) v31 = asuint(fsub(asfloat(s31), asfloat(v31))); // 01b20
        if (ex) v40 = asuint(rcp_(asfloat(v40))); // 01b24
        if (ex) v41 = asuint(fadd(asfloat(v43), asfloat(v41))); // 01b28
        if (ex) v39 = asuint(fadd(asfloat(v41), asfloat(v39))); // 01b2c
        if (ex) v31 = asuint(mul_legacy(asfloat(v31), asfloat(v40))); // 01b30
        if (ex) v39 = asuint(mul_legacy(asfloat(0xbfb8aa3bu), asfloat(v39))); // 01b34
        { uint2 _w = cbv_at(e_1_e0, 76u); s16 = view_dword(_w, 0u); } // 01b40
        if (ex) v31 = asuint(vmax(0.0f, asfloat(v31))); // 01b48
        if (ex) v31 = asuint(mul_legacy(asfloat(v39), asfloat(v31))); // 01b4c
        if (ex) v31 = asuint(mul_legacy(asfloat(s16), asfloat(v31))); // 01b54
        if (ex) v31 = asuint(exp2_(asfloat(v31))); // 01b58
        if (ex) v31 = asuint(fsub(1.0f, asfloat(v31))); // 01b5c
        if (ex) v30 = asuint(vmax(asfloat(v30), asfloat(v31))); // 01b60
    }
    live = live || j_01b64; // 01b64
    if (live) {
        ex = m14; // 01b64
        { uint2 _w = cbv_at(e_1_e0, 80u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s16 = _q0.x; s17 = _q0.y; s18 = _q0.z; s19 = _q0.w; uint4 _q4 = _b.Load4(_o + 16u); s20 = _q4.x; s21 = _q4.y; s22 = _q4.z; s23 = _q4.w; } // 01b70
        if (ex) v30 = asuint(saturate(vmax(asfloat(v30), asfloat(v30)))); // 01b78
        if (ex) v40 = 0x8u & v8; // 01b80
        if (ex) v39 = 0x3f800000u; // 01b84
        { uint2 _w = cbv_at(e_1_e0, 112u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s24 = _q0.x; s25 = _q0.y; s26 = _q0.z; s27 = _q0.w; } // 01b8c
        if (ex) v28 = vcc ? s21 : v28; // 01b94
        if (ex) v31 = asuint(fmad(asfloat(s17), asfloat(v30), asfloat(s16))); // 01b9c
        m20 = ex; // 01ba4
        if (ex) v28 = m12 ? s22 : v28; // 01ba8
        if (ex) v30 = m10 ? s23 : v28; // 01bb0
        if (ex) v28 = s24; // 01bbc
        if (ex) v28 = vcc ? s25 : v28; // 01bc0
        if (ex) v28 = m12 ? s26 : v28; // 01bc8
        if (ex) v28 = m10 ? s27 : v28; // 01bd0
        if (ex) v31 = asuint(mul_legacy(asfloat(v31), asfloat(v28))); // 01bd8
        ex = ex && (0x0u == v40); // 01bdc
        j_01c00 = j_01c00 || (!ex); live = !(!ex); // 01be0
    }
    if (live) {
        if (ex) { float4 _t = tex(list_word(0u, 0x760u)).Load(int3(uint2(v37, v38), 0)); v39 = asuint(_t.x); } // 01bf4
    }
    live = live || j_01c00; // 01c00
    if (live) {
        ex = m20; // 01c00
        if (ex) v28 = 0x0u; // 01c04
        m20 = ex; // 01c08
        ex = ex && (0.0f < asfloat(v39)); // 01c10
        j_01c3c = j_01c3c || (!ex); live = !(!ex); // 01c14
    }
    if (live) {
        { uint2 _w = cbv_at(e_1_e0, 80u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s12 = _q0.x; s13 = _q0.y; s14 = _q0.z; s15 = _q0.w; uint4 _q4 = _b.Load4(_o + 16u); s16 = _q4.x; s17 = _q4.y; s18 = _q4.z; s19 = _q4.w; } // 01c18
        if (ex) v28 = asuint(fadd(asfloat(s14), -1.0f)); // 01c24
        if (ex) v28 = asuint(fmad(asfloat(v28), asfloat(v39), 1.0f)); // 01c2c
        if (ex) v30 = asuint(mul_legacy(asfloat(v28), asfloat(v30))); // 01c34
        if (ex) v28 = v39; // 01c38
    }
    live = live || j_01c3c; // 01c3c
    if (live) {
        ex = m20; // 01c3c
        vcc = ex && m42; scc = vcc; // 01c40
        j_025b8 = j_025b8 || (!vcc); live = !(!vcc); // 01c44
    }
    if (live) {
        vcc = ex && (2.0f > asfloat(v30)); // 01c48
        m10 = m10 || vcc; scc = m10; // 01c4c
        vcc = ex && m40; scc = vcc; // 01c50
        if (ex) v39 = m10 ? 0x1u : 0x0u; // 01c54
        j_01cd8 = j_01cd8 || (!vcc); live = !(!vcc); // 01c5c
    }
    if (live) {
        if (ex) v37 = 0xffffffffu; // 01c60
        m10 = (m10 != true); scc = m10; // 01c64
        { bool _t = m10; m24 = ex; ex = ex && _t; scc = ex; } // 01c68
        j_01cc8 = j_01cc8 || (!ex); live = !(!ex); // 01c6c
    }
    if (live) {
        s20 = 0x92u; // 01c78
        s21 = 0xc00000u; // 01c7c
        s22 = 0x14000000u; // 01c84
        s23 = 0x0u; // 01c88
        if (ex) { float4 _t = tex(list_word(0u, 0x520u)).SampleLevel(samp_2, float2(asfloat(v26), asfloat(v27)), 0.0f); v37 = asuint(_t.x); v38 = asuint(_t.y); } // 01c90
        if (ex) v37 = asuint(fsub(asfloat(v29), asfloat(v37))); // 01ca0
        if (ex) v35 = asuint(fmad(0.5f, asfloat(v35), asfloat(v38))); // 01ca4
        if (ex) v37 = asuint(mul_legacy(asfloat(v37), asfloat(v31))); // 01cac
        vcc = ex && (asfloat(v29) > asfloat(v35)); // 01cb0
        m10 = ex && (!(2.0f < asfloat(v37))); // 01cb4
        m10 = m10 || vcc; scc = m10; // 01cbc
        if (ex) v37 = m10 ? 0xffffffffu : 0x0u; // 01cc0
    }
    live = live || j_01cc8; // 01cc8
    if (live) {
        ex = m24; // 01cc8
        vcc = ex && (0xffffffffu == v37); // 01ccc
        if (ex) v39 = vcc ? 0x1u : 0x0u; // 01cd0
    }
    live = live || j_01cd8; // 01cd8
    if (live) {
        if (ex) v35 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v36))); // 01ce0
        if (ex) v37 = asuint(mul_legacy(0.5f, asfloat(v32))); // 01ce8
        if (ex) v38 = asuint(fadd(asfloat(v36), asfloat(v36))); // 01cec
        if (ex) v41 = asuint(mul_legacy(asfloat(0xbe000000u), asfloat(v32))); // 01cf0
        if (ex) v42 = asuint(mul_legacy(0.5f, asfloat(v36))); // 01cf8
        if (ex) v35 = asuint(fmad(asfloat(s63), asfloat(v35), asfloat(v27))); // 01cfc
        if (ex) v37 = asuint(fmad(asfloat(s63), asfloat(v37), asfloat(v27))); // 01d04
        if (ex) v38 = asuint(fmad(asfloat(s62), asfloat(v38), asfloat(v26))); // 01d0c
        if (ex) v40 = asuint(fmad(asfloat(s62), fneg(asfloat(v32)), asfloat(v26))); // 01d14
        s23 = 0x0u; // 01d1c
        s22 = 0x18500000u; // 01d20
        s21 = 0xc00000u; // 01d28
        s20 = 0x3092u; // 01d30
        if (ex) v42 = asuint(fmad(asfloat(s62), asfloat(v42), asfloat(v26))); // 01d34
        if (ex) v41 = asuint(fmad(asfloat(s63), asfloat(v41), asfloat(v27))); // 01d3c
        m34 = ex; // 01d44
        if (ex) { float _t = tex(e_0_360).SampleCmpLevelZero(samp_3, float2(asfloat(v40), asfloat(v35)), asfloat(v29)); v35 = asuint(_t); } // 01d4c
        if (ex) { float _t = tex(e_0_360).SampleCmpLevelZero(samp_3, float2(asfloat(v38), asfloat(v37)), asfloat(v29)); v37 = asuint(_t); } // 01d58
        if (ex) { float _t = tex(e_0_360).SampleCmpLevelZero(samp_3, float2(asfloat(v42), asfloat(v41)), asfloat(v29)); v38 = asuint(_t); } // 01d64
        if (ex) v35 = asuint(fadd(asfloat(v37), asfloat(v35))); // 01d74
        if (ex) v35 = asuint(fadd(asfloat(v35), asfloat(v38))); // 01d7c
        if (ex) v38 = 0x0u; // 01d80
        if (ex) v37 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v35))); // 01d84
        ex = ex && (0x0u == v39); // 01d8c
        j_02590 = j_02590 || (!ex); live = !(!ex); // 01d90
    }
    if (live) {
        vcc = ex && (asfloat(0x38d1b717u) <= asfloat(v37)); // 01d94
        if (ex) v39 = 0x0u; // 01d9c
        m10 = (m8 != true); scc = m10; // 01da0
        m10 = m10 || vcc; scc = m10; // 01da4
        { bool _t = m10; m36 = ex; ex = ex && _t; scc = ex; } // 01da8
        j_02584 = j_02584 || (!ex); live = !(!ex); // 01dac
    }
    if (live) {
        if (ex) v36 = asuint(mul_legacy(asfloat(v30), asfloat(v36))); // 01db0
        if (ex) v32 = asuint(mul_legacy(asfloat(v30), asfloat(v32))); // 01db4
        if (ex) v38 = v26; // 01dc0
        if (ex) v39 = v27; // 01dc4
        if (ex) v40 = asuint(mul_legacy(asfloat(s62), asfloat(v36))); // 01dc8
        if (ex) v41 = asuint(mul_legacy(asfloat(v32), asfloat(v33))); // 01dcc
        if (ex) v33 = asuint(mul_legacy(asfloat(v36), asfloat(v33))); // 01dd0
        if (ex) v32 = asuint(mul_legacy(asfloat(s62), asfloat(v32))); // 01dd4
        s20 = 0x92u; // 01dd8
        if (ex) v36 = asuint(mul_legacy(asfloat(0x3f7746eau), asfloat(v40))); // 01ddc
        if (ex) v42 = asuint(mul_legacy(asfloat(0x3f7746eau), asfloat(v41))); // 01de4
        if (ex) v44 = asuint(mul_legacy(asfloat(0x3f3504f1u), asfloat(v33))); // 01dec
        if (ex) v43 = asuint(mul_legacy(asfloat(0x3f3504f1u), asfloat(v32))); // 01df4
        if (ex) v46 = asuint(mul_legacy(asfloat(0x3e8483f2u), asfloat(v41))); // 01dfc
        if (ex) v36 = asuint(fmad(asfloat(0x3e8483efu), asfloat(v32), fneg(asfloat(v36)))); // 01e04
        if (ex) v42 = asuint(fmad(asfloat(0x3e8483efu), asfloat(v33), asfloat(v42))); // 01e10
        if (ex) v45 = asuint(mul_legacy(asfloat(0x3e8483f2u), asfloat(v40))); // 01e18
        s21 = 0xc00000u; // 01e20
        s22 = 0x14000000u; // 01e28
        if (ex) v38 = asuint(fmad(asfloat(0x3d3504f3u), asfloat(v36), asfloat(v38))); // 01e2c
        if (ex) v39 = asuint(fmad(asfloat(0x3d3504f3u), asfloat(v42), asfloat(v39))); // 01e34
        if (ex) v36 = asuint(fmad(asfloat(0x3f3504f5u), asfloat(v40), fneg(asfloat(v43)))); // 01e3c
        if (ex) v43 = v26; // 01e48
        if (ex) v42 = asuint(fmad(asfloat(0xbf3504f5u), asfloat(v41), fneg(asfloat(v44)))); // 01e4c
        if (ex) v44 = v27; // 01e58
        s23 = 0x0u; // 01e5c
        if (ex) v46 = asuint(fmad(asfloat(0x3f7746eau), asfloat(v33), asfloat(v46))); // 01e60
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v38), asfloat(v39)), 0.0f); v38 = asuint(_t.x); } // 01e6c
        if (ex) v43 = asuint(fmad(asfloat(0x3dc2beedu), asfloat(v36), asfloat(v43))); // 01e78
        if (ex) v44 = asuint(fmad(asfloat(0x3dc2beedu), asfloat(v42), asfloat(v44))); // 01e80
        if (ex) v42 = v27; // 01e88
        if (ex) v36 = asuint(fmad(asfloat(0x3f7746eau), asfloat(v32), fneg(asfloat(v45)))); // 01e8c
        if (ex) v39 = v26; // 01e98
        if (ex) v45 = asuint(mul_legacy(asfloat(0x3f7746e8u), asfloat(v32))); // 01e9c
        if (ex) v47 = asuint(mul_legacy(asfloat(0x3f7746e8u), asfloat(v33))); // 01ea4
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v43), asfloat(v44)), 0.0f); v43 = asuint(_t.x); } // 01eac
        if (ex) v42 = asuint(fmad(asfloat(0x3e214c66u), asfloat(v46), asfloat(v42))); // 01eb8
        if (ex) v39 = asuint(fmad(asfloat(0x3e214c66u), asfloat(v36), asfloat(v39))); // 01ec0
        if (ex) v36 = asuint(fmad(asfloat(0xbe8483fbu), asfloat(v40), fneg(asfloat(v45)))); // 01ec8
        if (ex) v45 = v26; // 01ed4
        if (ex) v44 = asuint(fmad(asfloat(0x3e8483fbu), asfloat(v41), fneg(asfloat(v47)))); // 01ed8
        if (ex) v46 = v27; // 01ee4
        if (ex) v47 = asuint(mul_legacy(asfloat(0x3f3504f3u), asfloat(v40))); // 01ee8
        if (ex) v48 = asuint(mul_legacy(asfloat(0x3f3504f3u), asfloat(v41))); // 01ef0
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v39), asfloat(v42)), 0.0f); v39 = asuint(_t.x); } // 01ef8
        if (ex) v45 = asuint(fmad(asfloat(0x3e6b26a9u), asfloat(v36), asfloat(v45))); // 01f04
        if (ex) v46 = asuint(fmad(asfloat(0x3e6b26a9u), asfloat(v44), asfloat(v46))); // 01f0c
        if (ex) v47 = asuint(fmad(asfloat(0x3f3504f4u), asfloat(v32), asfloat(v47))); // 01f14
        if (ex) v42 = v26; // 01f1c
        if (ex) v36 = asuint(fmad(asfloat(0x3f3504f4u), asfloat(v33), fneg(asfloat(v48)))); // 01f20
        if (ex) v44 = v27; // 01f2c
        if (ex) v48 = asuint(mul_legacy(asfloat(0x3e8483fdu), asfloat(v32))); // 01f30
        if (ex) v49 = asuint(mul_legacy(asfloat(0x3e8483fdu), asfloat(v33))); // 01f38
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v45), asfloat(v46)), 0.0f); v45 = asuint(_t.x); } // 01f40
        if (ex) v42 = asuint(fmad(asfloat(0x3e9edebeu), asfloat(v47), asfloat(v42))); // 01f4c
        if (ex) v44 = asuint(fmad(asfloat(0x3e9edebeu), asfloat(v36), asfloat(v44))); // 01f54
        if (ex) v36 = asuint(fmad(asfloat(0xbf7746e8u), asfloat(v40), fneg(asfloat(v48)))); // 01f5c
        if (ex) v47 = v26; // 01f68
        if (ex) v46 = asuint(fmad(asfloat(0x3f7746e8u), asfloat(v41), fneg(asfloat(v49)))); // 01f6c
        if (ex) v48 = v27; // 01f78
        if (ex) v49 = asuint(mul_legacy(asfloat(0x3e8483b2u), asfloat(v32))); // 01f7c
        if (ex) v50 = asuint(mul_legacy(asfloat(0x3e8483b2u), asfloat(v33))); // 01f84
        if (ex) v51 = asuint(mul_legacy(asfloat(0x3f3504f8u), asfloat(v41))); // 01f8c
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v42), asfloat(v44)), 0.0f); v42 = asuint(_t.x); } // 01f94
        if (ex) v47 = asuint(fmad(asfloat(0x3ecc1ca0u), asfloat(v36), asfloat(v47))); // 01fa0
        if (ex) v48 = asuint(fmad(asfloat(0x3ecc1ca0u), asfloat(v46), asfloat(v48))); // 01fa8
        if (ex) v36 = asuint(fmad(asfloat(0x3f7746f2u), asfloat(v40), fneg(asfloat(v49)))); // 01fb0
        if (ex) v46 = v26; // 01fbc
        if (ex) v44 = asuint(fmad(asfloat(0xbf7746f2u), asfloat(v41), fneg(asfloat(v50)))); // 01fc0
        if (ex) v49 = v27; // 01fcc
        if (ex) v50 = asuint(mul_legacy(asfloat(0x3f3504f8u), asfloat(v40))); // 01fd0
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v47), asfloat(v48)), 0.0f); v47 = asuint(_t.x); } // 01fd8
        if (ex) v46 = asuint(fmad(asfloat(0x3efcfb72u), asfloat(v36), asfloat(v46))); // 01fe4
        if (ex) v51 = asuint(fmad(asfloat(0x3f3504efu), asfloat(v33), asfloat(v51))); // 01fec
        if (ex) v49 = asuint(fmad(asfloat(0x3efcfb72u), asfloat(v44), asfloat(v49))); // 01ff4
        if (ex) v48 = v27; // 01ffc
        if (ex) v36 = asuint(fmad(asfloat(0x3f3504efu), asfloat(v32), fneg(asfloat(v50)))); // 02000
        if (ex) v44 = v26; // 0200c
        if (ex) v50 = asuint(mul_legacy(asfloat(0x3f7746e7u), asfloat(v32))); // 02010
        if (ex) v52 = asuint(mul_legacy(asfloat(0x3f7746e7u), asfloat(v33))); // 02018
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v46), asfloat(v49)), 0.0f); v46 = asuint(_t.x); } // 02020
        if (ex) v48 = asuint(fmad(asfloat(0x3f189d5fu), asfloat(v51), asfloat(v48))); // 0202c
        if (ex) v44 = asuint(fmad(asfloat(0x3f189d5fu), asfloat(v36), asfloat(v44))); // 02034
        if (ex) v36 = asuint(fmad(asfloat(0x3e848408u), asfloat(v40), fneg(asfloat(v50)))); // 0203c
        if (ex) v50 = v26; // 02048
        if (ex) v49 = asuint(fmad(asfloat(0xbe848408u), asfloat(v41), fneg(asfloat(v52)))); // 0204c
        if (ex) v51 = v27; // 02058
        if (ex) v52 = asuint(mul_legacy(asfloat(0x3e848388u), asfloat(v40))); // 0205c
        if (ex) v53 = asuint(mul_legacy(asfloat(0x3e848388u), asfloat(v41))); // 02064
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v44), asfloat(v48)), 0.0f); v44 = asuint(_t.x); } // 0206c
        if (ex) v50 = asuint(fmad(asfloat(0x3f3452f1u), asfloat(v36), asfloat(v50))); // 02078
        if (ex) v51 = asuint(fmad(asfloat(0x3f3452f1u), asfloat(v49), asfloat(v51))); // 02080
        if (ex) v52 = asuint(fmad(asfloat(0x3f7746f8u), asfloat(v32), asfloat(v52))); // 02088
        if (ex) v48 = v26; // 02090
        if (ex) v36 = asuint(fmad(asfloat(0x3f7746f8u), asfloat(v33), fneg(asfloat(v53)))); // 02094
        if (ex) v49 = v27; // 020a0
        if (ex) v53 = asuint(mul_legacy(asfloat(0x3f350507u), asfloat(v32))); // 020a4
        if (ex) v54 = asuint(mul_legacy(asfloat(0x3f350507u), asfloat(v33))); // 020ac
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v50), asfloat(v51)), 0.0f); v50 = asuint(_t.x); } // 020b4
        if (ex) v48 = asuint(fmad(asfloat(0x3f518867u), asfloat(v52), asfloat(v48))); // 020c0
        if (ex) v49 = asuint(fmad(asfloat(0x3f518867u), asfloat(v36), asfloat(v49))); // 020c8
        if (ex) v36 = asuint(fmad(asfloat(0xbf3504e0u), asfloat(v40), fneg(asfloat(v53)))); // 020d0
        if (ex) v51 = asuint(fmad(asfloat(0x3f3504e0u), asfloat(v41), fneg(asfloat(v54)))); // 020dc
        if (ex) v52 = v26; // 020e8
        if (ex) v53 = v27; // 020ec
        if (ex) v40 = asuint(mul_legacy(asfloat(0x3f7746e9u), asfloat(v40))); // 020f0
        if (ex) v41 = asuint(mul_legacy(asfloat(0x3f7746e9u), asfloat(v41))); // 020f8
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v48), asfloat(v49)), 0.0f); v48 = asuint(_t.x); } // 02100
        if (ex) v52 = asuint(fmad(asfloat(0x3f702af7u), asfloat(v36), asfloat(v52))); // 0210c
        if (ex) v53 = asuint(fmad(asfloat(0x3f702af7u), asfloat(v51), asfloat(v53))); // 02114
        if (ex) v40 = asuint(fmad(asfloat(0x3e8483f4u), asfloat(v32), asfloat(v40))); // 0211c
        if (ex) v32 = asuint(fmad(asfloat(0x3e8483f4u), asfloat(v33), fneg(asfloat(v41)))); // 02124
        if (ex) v36 = v29; // 02130
        if (ex) v41 = v29; // 02134
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v52), asfloat(v53)), 0.0f); v33 = asuint(_t.x); } // 02138
        if (ex) v26 = asuint(fmad(asfloat(0x3f88152fu), asfloat(v40), asfloat(v26))); // 02144
        if (ex) v27 = asuint(fmad(asfloat(0x3f88152fu), asfloat(v32), asfloat(v27))); // 0214c
        if (ex) v32 = v29; // 02154
        if (ex) v40 = v29; // 02158
        if (ex) v49 = v29; // 0215c
        if (ex) v51 = v29; // 02160
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(_t.x); } // 02164
        if (ex) v27 = asuint(fmul(fmad(asfloat(v28), 0.5f, 0.5f), 2.0f)); // 02170
        if (ex) v52 = v29; // 02178
        if (ex) v53 = v29; // 0217c
        if (ex) v54 = v29; // 02180
        if (ex) v56 = v29; // 02184
        if (ex) v27 = asuint(mul_legacy(asfloat(v30), asfloat(v27))); // 02188
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v34))); // 0218c
        if (ex) v34 = v29; // 02190
        if (ex) v32 = asuint(fmad(asfloat(0xbd3504f3u), asfloat(v27), asfloat(v32))); // 02194
        if (ex) v36 = asuint(fmad(asfloat(0xbdc2beedu), asfloat(v27), asfloat(v36))); // 0219c
        if (ex) v40 = asuint(fmad(asfloat(0xbe214c66u), asfloat(v27), asfloat(v40))); // 021a4
        if (ex) v34 = asuint(fmad(asfloat(0xbe6b26a9u), asfloat(v27), asfloat(v34))); // 021ac
        if (ex) v41 = asuint(fmad(asfloat(0xbe9edebeu), asfloat(v27), asfloat(v41))); // 021b4
        if (ex) v49 = asuint(fmad(asfloat(0xbecc1ca0u), asfloat(v27), asfloat(v49))); // 021bc
        if (ex) v51 = asuint(fmad(asfloat(0xbefcfb72u), asfloat(v27), asfloat(v51))); // 021c4
        if (ex) v52 = asuint(fmad(asfloat(0xbf189d5fu), asfloat(v27), asfloat(v52))); // 021cc
        if (ex) v53 = asuint(fmad(asfloat(0xbf3452f1u), asfloat(v27), asfloat(v53))); // 021d4
        if (ex) v54 = asuint(fmad(asfloat(0xbf702af7u), asfloat(v27), asfloat(v54))); // 021dc
        if (ex) v56 = asuint(fmad(asfloat(0xbf88152fu), asfloat(v27), asfloat(v56))); // 021e4
        m18 = ex && (asfloat(v32) > asfloat(v38)); // 021f0
        if (ex) v32 = v29; // 021f8
        if (ex) v32 = asuint(fmad(asfloat(0xbf518867u), asfloat(v27), asfloat(v32))); // 021fc
        m10 = ex && (asfloat(v36) > asfloat(v43)); // 02208
        if (ex) v36 = m18 ? 0x3f74afb1u : 0x0u; // 02210
        vcc = ex && (asfloat(v40) > asfloat(v39)); // 02220
        if (ex) v40 = m10 ? 0x3f67a822u : 0x0u; // 02224
        if (ex) v55 = asuint(fadd(asfloat(v40), asfloat(v36))); // 02230
        if (ex) v36 = asuint(mul_legacy(asfloat(v36), asfloat(v38))); // 02234
        m12 = ex && (asfloat(v34) > asfloat(v45)); // 0223c
        if (ex) v34 = vcc ? 0x3f57ace6u : 0x0u; // 02244
        if (ex) v36 = asuint(fmad(asfloat(v40), asfloat(v43), asfloat(v36))); // 02250
        if (ex) v55 = asuint(fadd(asfloat(v55), asfloat(v34))); // 02254
        if (ex) v36 = asuint(fmad(asfloat(v34), asfloat(v39), asfloat(v36))); // 02258
        m14 = ex && (asfloat(v41) > asfloat(v42)); // 02260
        if (ex) v41 = m12 ? 0x3f453656u : 0x0u; // 02268
        if (ex) v38 = asuint(fadd(asfloat(v55), asfloat(v41))); // 02274
        if (ex) v36 = asuint(fmad(asfloat(v41), asfloat(v45), asfloat(v36))); // 02278
        m16 = ex && (asfloat(v49) > asfloat(v47)); // 02280
        if (ex) v49 = m14 ? 0x3f3090a1u : 0x0u; // 02288
        if (ex) v38 = asuint(fadd(asfloat(v38), asfloat(v49))); // 02294
        if (ex) v36 = asuint(fmad(asfloat(v49), asfloat(v42), asfloat(v36))); // 02298
        m20 = ex && (asfloat(v51) > asfloat(v46)); // 022a0
        if (ex) v51 = m16 ? 0x3f19f1b0u : 0x0u; // 022a8
        if (ex) v40 = m20 ? 0x3f018247u : 0x0u; // 022b4
        if (ex) v34 = asuint(fadd(asfloat(v38), asfloat(v51))); // 022c0
        if (ex) v36 = asuint(fmad(asfloat(v51), asfloat(v47), asfloat(v36))); // 022c4
        m22 = ex && (asfloat(v52) > asfloat(v44)); // 022cc
        if (ex) v34 = asuint(fadd(asfloat(v34), asfloat(v40))); // 022d4
        if (ex) v36 = asuint(fmad(asfloat(v40), asfloat(v46), asfloat(v36))); // 022d8
        if (ex) v38 = m22 ? 0x3ecec542u : 0x0u; // 022dc
        m24 = ex && (asfloat(v53) > asfloat(v50)); // 022ec
        if (ex) v34 = asuint(fadd(asfloat(v34), asfloat(v38))); // 022f4
        if (ex) v36 = asuint(fmad(asfloat(v38), asfloat(v44), asfloat(v36))); // 022f8
        m26 = ex && (asfloat(v32) > asfloat(v48)); // 02300
        if (ex) v32 = m24 ? 0x3e975a1eu : 0x0u; // 02308
        if (ex) v27 = m26 ? 0x3e39de64u : 0x0u; // 02314
        if (ex) v34 = asuint(fadd(asfloat(v34), asfloat(v32))); // 02320
        m28 = ex && (asfloat(v54) > asfloat(v33)); // 02328
        if (ex) v36 = asuint(fmad(asfloat(v32), asfloat(v50), asfloat(v36))); // 02330
        if (ex) v34 = asuint(fadd(asfloat(v34), asfloat(v27))); // 02334
        if (ex) v39 = m28 ? 0x3d7d5090u : 0x0u; // 02338
        if (ex) v36 = asuint(fmad(asfloat(v27), asfloat(v48), asfloat(v36))); // 02344
        m30 = ex && (asfloat(v56) > asfloat(v26)); // 0234c
        if (ex) v34 = asuint(fadd(asfloat(v34), asfloat(v39))); // 02354
        if (ex) v36 = asuint(fmad(asfloat(v39), asfloat(v33), asfloat(v36))); // 02358
        if (ex) v40 = m30 ? 0xbd8152f0u : 0x0u; // 0235c
        if (ex) v32 = asuint(fadd(asfloat(v34), asfloat(v40))); // 02368
        if (ex) v36 = asuint(fmad(asfloat(v40), asfloat(v26), asfloat(v36))); // 0236c
        if (ex) v26 = asuint(rcp_(asfloat(v30))); // 02370
        if (ex) v30 = asuint(mul_legacy(asfloat(0x39aaaaabu), asfloat(v35))); // 02374
        if (ex) v27 = asuint(vmax(asfloat(0x3727c5acu), asfloat(v32))); // 0237c
        m32 = ex && ((0.0f < asfloat(v32)) || (0.0f > asfloat(v32))); // 02384
        if (ex) v30 = m8 ? 0x3a800000u : v30; // 0238c
        if (ex) v27 = asuint(rcp_(asfloat(v27))); // 02398
        if (ex) v29 = asuint(fmad(fneg(asfloat(v36)), asfloat(v27), asfloat(v29))); // 0239c
        if (ex) v27 = asuint(mul_legacy(asfloat(v29), asfloat(v31))); // 023a4
        if (ex) v27 = m32 ? v27 : 0x0u; // 023a8
        if (ex) v26 = asuint(saturate(mul_legacy(asfloat(v27), asfloat(v26)))); // 023b0
        if (ex) v26 = asuint(vmax(asfloat(0x3d000000u), asfloat(v26))); // 023b8
        if (ex) v27 = asuint(mul_legacy(asfloat(v26), asfloat(v26))); // 023c0
        if (ex) v26 = asuint(saturate(mul_legacy(asfloat(0x40400000u), asfloat(v26)))); // 023c4
        if (ex) v29 = asuint(vmin(asfloat(0x3affffffu), asfloat(v27))); // 023d0
        if (ex) v31 = asuint(vmin(asfloat(0x3c1425eeu), asfloat(v27))); // 023d8
        if (ex) v32 = asuint(vmin(asfloat(0x3ccb425eu), asfloat(v27))); // 023e0
        if (ex) v33 = asuint(vmin(asfloat(0x3d580000u), asfloat(v27))); // 023e8
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v28))); // 023f0
        if (ex) v29 = asuint(saturate(fadd(asfloat(0xba800000u), asfloat(v29)))); // 023f4
        if (ex) v31 = asuint(saturate(fadd(asfloat(0xbaffffffu), asfloat(v31)))); // 02400
        if (ex) v32 = asuint(saturate(fadd(asfloat(0xbc1425eeu), asfloat(v32)))); // 0240c
        if (ex) v33 = asuint(saturate(fadd(asfloat(0xbccb425eu), asfloat(v33)))); // 02418
        if (ex) v29 = m18 ? 0x0u : v29; // 02424
        if (ex) v31 = m10 ? 0x0u : v31; // 0242c
        if (ex) v32 = vcc ? 0x0u : v32; // 02434
        if (ex) v33 = m12 ? 0x0u : v33; // 0243c
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v30))); // 02444
        if (ex) v30 = asuint(vmin(asfloat(0x3dc52f69u), asfloat(v27))); // 02448
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v31))); // 02450
        if (ex) v31 = asuint(vmin(asfloat(0x3e22bda2u), asfloat(v27))); // 02454
        if (ex) v30 = asuint(saturate(fadd(asfloat(0xbd580000u), asfloat(v30)))); // 0245c
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v32))); // 02468
        if (ex) v32 = asuint(vmin(asfloat(0x3e79ffffu), asfloat(v27))); // 0246c
        if (ex) v31 = asuint(saturate(fadd(asfloat(0xbdc52f69u), asfloat(v31)))); // 02474
        if (ex) v30 = m14 ? 0x0u : v30; // 02480
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v33))); // 02488
        if (ex) v33 = asuint(vmin(asfloat(0x3eb5f683u), asfloat(v27))); // 0248c
        if (ex) v32 = asuint(saturate(fadd(asfloat(0xbe22bda2u), asfloat(v32)))); // 02494
        if (ex) v31 = m16 ? 0x0u : v31; // 024a0
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v30))); // 024a8
        if (ex) v30 = asuint(vmin(asfloat(0x3efe097cu), asfloat(v27))); // 024ac
        if (ex) v33 = asuint(saturate(fadd(asfloat(0xbe79ffffu), asfloat(v33)))); // 024b4
        if (ex) v32 = m20 ? 0x0u : v32; // 024c0
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v31))); // 024c8
        if (ex) v31 = asuint(vmin(asfloat(0x3f2b8001u), asfloat(v27))); // 024cc
        if (ex) v30 = asuint(saturate(fadd(asfloat(0xbeb5f683u), asfloat(v30)))); // 024d4
        if (ex) v33 = m22 ? 0x0u : v33; // 024e0
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v32))); // 024e8
        if (ex) v32 = asuint(vmin(asfloat(0x3f615096u), asfloat(v27))); // 024ec
        if (ex) v31 = asuint(saturate(fadd(asfloat(0xbefe097cu), asfloat(v31)))); // 024f4
        if (ex) v30 = m24 ? 0x0u : v30; // 02500
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v33))); // 02508
        if (ex) v32 = asuint(saturate(fadd(asfloat(0xbf2b8001u), asfloat(v32)))); // 0250c
        if (ex) v33 = asuint(vmin(asfloat(0x3f90ad07u), asfloat(v27))); // 02518
        if (ex) v31 = m26 ? 0x0u : v31; // 02520
        if (ex) v27 = asuint(rcp_(asfloat(v27))); // 02528
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v30))); // 0252c
        if (ex) v32 = m28 ? 0x0u : v32; // 02530
        if (ex) v30 = asuint(saturate(fadd(asfloat(0xbf615096u), asfloat(v33)))); // 02538
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v31))); // 02544
        if (ex) v30 = m30 ? 0x0u : v30; // 02548
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v32))); // 02550
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v30))); // 02554
        if (ex) v27 = asuint(mul_legacy(asfloat(v29), asfloat(v27))); // 02558
        if (ex) v29 = asuint(mul_legacy(asfloat(v27), asfloat(v37))); // 0255c
        if (ex) v27 = m8 ? v29 : v27; // 02560
        if (ex) v39 = asuint(mul_legacy(asfloat(v27), asfloat(v27))); // 02568
        if (ex) v27 = asuint(fmad(asfloat(v27), -2.0f, asfloat(0x40400000u))); // 0256c
        if (ex) v27 = asuint(fmad(asfloat(v39), asfloat(v27), fneg(asfloat(v39)))); // 02578
        if (ex) v39 = asuint(fmad(asfloat(v26), asfloat(v27), asfloat(v39))); // 02580
    }
    live = live || j_02584; // 02584
    if (live) {
        ex = m36; // 02584
        if (ex) v38 = 0x1u; // 02588
        if (ex) v37 = v39; // 0258c
    }
    live = live || j_02590; // 02590
    if (live) {
        ex = m34; // 02590
        if (ex) v45 = 0x3f800000u; // 02594
        if (ex) v47 = v45; // 02598
        if (ex) v46 = v45; // 0259c
        j_03508 = true; live = false; // 025a0
    }
    live = live || j_025a4; // 025a4
    if (live) {
        if (ex) v26 = v30; // 025a4
        if (ex) v15 = v13; // 025a8
        if (ex) v14 = v13; // 025ac
        if (ex) v38 = 0x0u; // 025b0
        j_03590 = true; live = false; // 025b4
    }
    live = live || j_025b8; // 025b8
    if (live) {
        if (ex) v38 = asuint(fadd(asfloat(v36), asfloat(v36))); // 025c0
        if (ex) v35 = asuint(mul_legacy(asfloat(0x3e800000u), asfloat(v36))); // 025c4
        if (ex) v37 = asuint(mul_legacy(0.5f, asfloat(v32))); // 025cc
        if (ex) v41 = asuint(fmad(asfloat(s62), fneg(asfloat(v32)), asfloat(v26))); // 025d0
        s23 = 0x0u; // 025d8
        if (ex) v38 = asuint(fmad(asfloat(s62), asfloat(v38), asfloat(v26))); // 025dc
        if (ex) v40 = asuint(fmad(asfloat(s63), asfloat(v35), asfloat(v27))); // 025e4
        if (ex) v39 = asuint(fmad(asfloat(s63), asfloat(v37), asfloat(v27))); // 025ec
        if (ex) v35 = asuint(mul_legacy(asfloat(0xbe000000u), asfloat(v32))); // 025f4
        if (ex) v37 = asuint(mul_legacy(0.5f, asfloat(v36))); // 025fc
        s22 = 0x18500000u; // 02600
        s21 = 0xc00000u; // 02608
        s20 = 0x3092u; // 02610
        if (ex) v43 = asuint(fmad(asfloat(s63), asfloat(v35), asfloat(v27))); // 02614
        if (ex) v42 = asuint(fmad(asfloat(s62), asfloat(v37), asfloat(v26))); // 0261c
        if (ex) v46 = 0x3f800000u; // 02624
        m10 = (m8 != true); scc = m10; // 02628
        if (ex) { float _t = tex(e_0_360).SampleCmpLevelZero(samp_3, float2(asfloat(v41), asfloat(v40)), asfloat(v29)); v35 = asuint(_t); } // 02630
        if (ex) { float _t = tex(e_0_360).SampleCmpLevelZero(samp_3, float2(asfloat(v38), asfloat(v39)), asfloat(v29)); v37 = asuint(_t); } // 0263c
        if (ex) { float _t = tex(e_0_360).SampleCmpLevelZero(samp_3, float2(asfloat(v42), asfloat(v43)), asfloat(v29)); v44 = asuint(_t); } // 02648
        if (ex) v45 = v46; // 02654
        if (ex) v47 = v46; // 02658
        if (ex) v35 = asuint(fadd(asfloat(v37), asfloat(v35))); // 02660
        if (ex) v37 = 0x0u; // 02664
        if (ex) v44 = asuint(fadd(asfloat(v35), asfloat(v44))); // 0266c
        if (ex) v35 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v44))); // 02670
        vcc = ex && (asfloat(0x38d1b717u) <= asfloat(v35)); // 02678
        m10 = m10 || vcc; scc = m10; // 02680
        { bool _t = m10; m46 = ex; ex = ex && _t; scc = ex; } // 02684
        j_034fc = j_034fc || (!ex); live = !(!ex); // 02688
    }
    if (live) {
        if (ex) v45 = asuint(mul_legacy(asfloat(v30), asfloat(v36))); // 0268c
        if (ex) v37 = asuint(mul_legacy(asfloat(v30), asfloat(v32))); // 02690
        if (ex) v46 = asuint(fmul(fmad(asfloat(v28), 0.5f, 0.5f), 2.0f)); // 02694
        if (ex) v32 = asuint(mul_legacy(asfloat(s62), asfloat(v45))); // 026ac
        if (ex) v36 = asuint(mul_legacy(asfloat(v37), asfloat(v33))); // 026b0
        if (ex) v37 = asuint(mul_legacy(asfloat(s62), asfloat(v37))); // 026b4
        if (ex) v33 = asuint(mul_legacy(asfloat(v45), asfloat(v33))); // 026b8
        if (ex) v46 = asuint(mul_legacy(asfloat(v30), asfloat(v46))); // 026bc
        if (ex) v45 = asuint(mul_legacy(asfloat(0x3f7746eau), asfloat(v32))); // 026c0
        if (ex) v47 = asuint(mul_legacy(asfloat(0x3f7746eau), asfloat(v36))); // 026c8
        if (ex) v48 = v26; // 026d0
        if (ex) v49 = v27; // 026d4
        if (ex) v34 = asuint(mul_legacy(asfloat(v46), asfloat(v34))); // 026d8
        if (ex) v45 = asuint(fmad(asfloat(0x3e8483efu), asfloat(v37), fneg(asfloat(v45)))); // 026dc
        if (ex) v47 = asuint(fmad(asfloat(0x3e8483efu), asfloat(v33), asfloat(v47))); // 026e8
        if (ex) v46 = asuint(mul_legacy(asfloat(0x3f3504f1u), asfloat(v37))); // 026f0
        if (ex) v51 = asuint(mul_legacy(asfloat(0x3e8483f2u), asfloat(v32))); // 026f8
        s60 = 0x92u; // 02700
        if (ex) v48 = asuint(fmad(asfloat(0x3d3504f3u), asfloat(v45), asfloat(v48))); // 02704
        if (ex) v49 = asuint(fmad(asfloat(0x3d3504f3u), asfloat(v47), asfloat(v49))); // 0270c
        if (ex) v45 = asuint(fmad(asfloat(0x3f3504f5u), asfloat(v32), fneg(asfloat(v46)))); // 02714
        if (ex) v46 = asuint(mul_legacy(asfloat(0x3f3504f1u), asfloat(v33))); // 02720
        if (ex) v47 = v26; // 02728
        s61 = 0xc00000u; // 0272c
        s62 = 0x14000000u; // 02734
        s63 = 0x0u; // 02738
        if (ex) v46 = asuint(fmad(asfloat(0xbf3504f5u), asfloat(v36), fneg(asfloat(v46)))); // 0273c
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v48), asfloat(v49)), 0.0f); v50 = asuint(_t.x); } // 0274c
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v48), asfloat(v49)), 0.0f); v48 = asuint(_t.x); } // 02758
        if (ex) v47 = asuint(fmad(asfloat(0x3dc2beedu), asfloat(v45), asfloat(v47))); // 02764
        if (ex) v45 = v27; // 0276c
        if (ex) v49 = asuint(fmad(asfloat(0x3f7746eau), asfloat(v37), fneg(asfloat(v51)))); // 02770
        if (ex) v51 = asuint(mul_legacy(asfloat(0x3e8483f2u), asfloat(v36))); // 0277c
        if (ex) v52 = v26; // 02784
        if (ex) v53 = v27; // 02788
        if (ex) v45 = asuint(fmad(asfloat(0x3dc2beedu), asfloat(v46), asfloat(v45))); // 0278c
        if (ex) v46 = v27; // 02794
        if (ex) v51 = asuint(fmad(asfloat(0x3f7746eau), asfloat(v33), asfloat(v51))); // 02798
        if (ex) v52 = asuint(fmad(asfloat(0x3e214c66u), asfloat(v49), asfloat(v52))); // 027a0
        if (ex) v49 = asuint(mul_legacy(asfloat(0x3f7746e8u), asfloat(v37))); // 027a8
        if (ex) v54 = v26; // 027b0
        if (ex) v55 = v27; // 027b4
        if (ex) v46 = asuint(fmad(asfloat(0x3e214c66u), asfloat(v51), asfloat(v46))); // 027b8
        if (ex) v51 = v26; // 027c0
        if (ex) v49 = asuint(fmad(asfloat(0xbe8483fbu), asfloat(v32), fneg(asfloat(v49)))); // 027c4
        if (ex) v56 = v26; // 027d0
        if (ex) v57 = v27; // 027d4
        if (ex) v58 = v26; // 027d8
        if (ex) v59 = v27; // 027dc
        if (ex) v51 = asuint(fmad(asfloat(0x3e6b26a9u), asfloat(v49), asfloat(v51))); // 027e0
        if (ex) v49 = asuint(mul_legacy(asfloat(0x3f7746e8u), asfloat(v33))); // 027e8
        if (ex) v60 = v26; // 027f0
        if (ex) v61 = v27; // 027f4
        if (ex) v62 = v26; // 027f8
        if (ex) v63 = v27; // 027fc
        if (ex) v49 = asuint(fmad(asfloat(0x3e8483fbu), asfloat(v36), fneg(asfloat(v49)))); // 02800
        if (ex) v64 = v26; // 0280c
        if (ex) v65 = v27; // 02810
        if (ex) v66 = v26; // 02814
        if (ex) v67 = v27; // 02818
        if (ex) v53 = asuint(fmad(asfloat(0x3e6b26a9u), asfloat(v49), asfloat(v53))); // 0281c
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v47), asfloat(v45)), 0.0f); v49 = asuint(_t.x); } // 02824
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v47), asfloat(v45)), 0.0f); v45 = asuint(_t.x); } // 02830
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v52), asfloat(v46)), 0.0f); v47 = asuint(_t.x); } // 0283c
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v52), asfloat(v46)), 0.0f); v46 = asuint(_t.x); } // 02848
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v51), asfloat(v53)), 0.0f); v52 = asuint(_t.x); } // 02854
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v51), asfloat(v53)), 0.0f); v51 = asuint(_t.x); } // 02860
        if (ex) v53 = asuint(mul_legacy(asfloat(0x3f3504f3u), asfloat(v32))); // 0286c
        if (ex) v68 = v26; // 02874
        if (ex) v69 = v29; // 02878
        if (ex) v70 = v29; // 0287c
        if (ex) v71 = v29; // 02880
        if (ex) v53 = asuint(fmad(asfloat(0x3f3504f4u), asfloat(v37), asfloat(v53))); // 02884
        if (ex) v72 = v29; // 0288c
        if (ex) v73 = v29; // 02890
        if (ex) v74 = v29; // 02894
        if (ex) v75 = v29; // 02898
        if (ex) v54 = asuint(fmad(asfloat(0x3e9edebeu), asfloat(v53), asfloat(v54))); // 0289c
        if (ex) v53 = asuint(mul_legacy(asfloat(0x3f3504f3u), asfloat(v36))); // 028a4
        if (ex) v76 = v29; // 028ac
        if (ex) v77 = v29; // 028b0
        if (ex) v78 = v29; // 028b4
        if (ex) v79 = v29; // 028b8
        if (ex) v53 = asuint(fmad(asfloat(0x3f3504f4u), asfloat(v33), fneg(asfloat(v53)))); // 028bc
        if (ex) v69 = asuint(fmad(asfloat(0xbdc2beedu), asfloat(v34), asfloat(v69))); // 028c8
        if (ex) v70 = asuint(fmad(asfloat(0xbe214c66u), asfloat(v34), asfloat(v70))); // 028d0
        if (ex) v71 = asuint(fmad(asfloat(0xbe6b26a9u), asfloat(v34), asfloat(v71))); // 028d8
        if (ex) v72 = asuint(fmad(asfloat(0xbe9edebeu), asfloat(v34), asfloat(v72))); // 028e0
        if (ex) v55 = asuint(fmad(asfloat(0x3e9edebeu), asfloat(v53), asfloat(v55))); // 028e8
        if (ex) v53 = asuint(mul_legacy(asfloat(0x3e8483fdu), asfloat(v37))); // 028f0
        if (ex) v73 = asuint(fmad(asfloat(0xbecc1ca0u), asfloat(v34), asfloat(v73))); // 028f8
        if (ex) v74 = asuint(fmad(asfloat(0xbefcfb72u), asfloat(v34), asfloat(v74))); // 02900
        if (ex) v75 = asuint(fmad(asfloat(0xbf189d5fu), asfloat(v34), asfloat(v75))); // 02908
        if (ex) v76 = asuint(fmad(asfloat(0xbf3452f1u), asfloat(v34), asfloat(v76))); // 02910
        if (ex) v53 = asuint(fmad(asfloat(0xbf7746e8u), asfloat(v32), fneg(asfloat(v53)))); // 02918
        if (ex) v77 = asuint(fmad(asfloat(0xbf518867u), asfloat(v34), asfloat(v77))); // 02924
        if (ex) v78 = asuint(fmad(asfloat(0xbf702af7u), asfloat(v34), asfloat(v78))); // 0292c
        if (ex) v79 = asuint(fmad(asfloat(0xbf88152fu), asfloat(v34), asfloat(v79))); // 02934
        if (ex) v80 = v27; // 0293c
        if (ex) v56 = asuint(fmad(asfloat(0x3ecc1ca0u), asfloat(v53), asfloat(v56))); // 02940
        if (ex) v53 = asuint(mul_legacy(asfloat(0x3e8483fdu), asfloat(v33))); // 02948
        if (ex) v44 = asuint(mul_legacy(asfloat(0x39aaaaabu), asfloat(v44))); // 02950
        if (ex) v53 = asuint(fmad(asfloat(0x3f7746e8u), asfloat(v36), fneg(asfloat(v53)))); // 02958
        if (ex) v44 = m8 ? 0x3a800000u : v44; // 02964
        if (ex) v57 = asuint(fmad(asfloat(0x3ecc1ca0u), asfloat(v53), asfloat(v57))); // 02970
        if (ex) v53 = asuint(mul_legacy(asfloat(0x3e8483b2u), asfloat(v37))); // 02978
        if (ex) v53 = asuint(fmad(asfloat(0x3f7746f2u), asfloat(v32), fneg(asfloat(v53)))); // 02980
        if (ex) v58 = asuint(fmad(asfloat(0x3efcfb72u), asfloat(v53), asfloat(v58))); // 0298c
        if (ex) v53 = asuint(mul_legacy(asfloat(0x3e8483b2u), asfloat(v33))); // 02994
        if (ex) v53 = asuint(fmad(asfloat(0xbf7746f2u), asfloat(v36), fneg(asfloat(v53)))); // 0299c
        if (ex) v59 = asuint(fmad(asfloat(0x3efcfb72u), asfloat(v53), asfloat(v59))); // 029a8
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v54), asfloat(v55)), 0.0f); v53 = asuint(_t.x); } // 029b0
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v54), asfloat(v55)), 0.0f); v54 = asuint(_t.x); } // 029bc
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v56), asfloat(v57)), 0.0f); v55 = asuint(_t.x); } // 029c8
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v56), asfloat(v57)), 0.0f); v56 = asuint(_t.x); } // 029d4
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v58), asfloat(v59)), 0.0f); v57 = asuint(_t.x); } // 029e0
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v58), asfloat(v59)), 0.0f); v58 = asuint(_t.x); } // 029ec
        if (ex) v59 = asuint(mul_legacy(asfloat(0x3f3504f8u), asfloat(v32))); // 029f8
        if (ex) v59 = asuint(fmad(asfloat(0x3f3504efu), asfloat(v37), fneg(asfloat(v59)))); // 02a00
        if (ex) v60 = asuint(fmad(asfloat(0x3f189d5fu), asfloat(v59), asfloat(v60))); // 02a0c
        if (ex) v59 = asuint(mul_legacy(asfloat(0x3f3504f8u), asfloat(v36))); // 02a14
        if (ex) v59 = asuint(fmad(asfloat(0x3f3504efu), asfloat(v33), asfloat(v59))); // 02a1c
        if (ex) v61 = asuint(fmad(asfloat(0x3f189d5fu), asfloat(v59), asfloat(v61))); // 02a24
        if (ex) v59 = asuint(mul_legacy(asfloat(0x3f7746e7u), asfloat(v37))); // 02a2c
        if (ex) v59 = asuint(fmad(asfloat(0x3e848408u), asfloat(v32), fneg(asfloat(v59)))); // 02a34
        if (ex) v62 = asuint(fmad(asfloat(0x3f3452f1u), asfloat(v59), asfloat(v62))); // 02a40
        if (ex) v59 = asuint(mul_legacy(asfloat(0x3f7746e7u), asfloat(v33))); // 02a48
        if (ex) v59 = asuint(fmad(asfloat(0xbe848408u), asfloat(v36), fneg(asfloat(v59)))); // 02a50
        if (ex) v63 = asuint(fmad(asfloat(0x3f3452f1u), asfloat(v59), asfloat(v63))); // 02a5c
        if (ex) v59 = asuint(mul_legacy(asfloat(0x3e848388u), asfloat(v32))); // 02a64
        if (ex) v59 = asuint(fmad(asfloat(0x3f7746f8u), asfloat(v37), asfloat(v59))); // 02a6c
        if (ex) v64 = asuint(fmad(asfloat(0x3f518867u), asfloat(v59), asfloat(v64))); // 02a74
        if (ex) v59 = asuint(mul_legacy(asfloat(0x3e848388u), asfloat(v36))); // 02a7c
        if (ex) v59 = asuint(fmad(asfloat(0x3f7746f8u), asfloat(v33), fneg(asfloat(v59)))); // 02a84
        if (ex) v65 = asuint(fmad(asfloat(0x3f518867u), asfloat(v59), asfloat(v65))); // 02a90
        if (ex) v59 = asuint(mul_legacy(asfloat(0x3f350507u), asfloat(v37))); // 02a98
        if (ex) v59 = asuint(fmad(asfloat(0xbf3504e0u), asfloat(v32), fneg(asfloat(v59)))); // 02aa0
        if (ex) v66 = asuint(fmad(asfloat(0x3f702af7u), asfloat(v59), asfloat(v66))); // 02aac
        if (ex) v59 = asuint(mul_legacy(asfloat(0x3f350507u), asfloat(v33))); // 02ab4
        if (ex) v59 = asuint(fmad(asfloat(0x3f3504e0u), asfloat(v36), fneg(asfloat(v59)))); // 02abc
        if (ex) v67 = asuint(fmad(asfloat(0x3f702af7u), asfloat(v59), asfloat(v67))); // 02ac8
        if (ex) v59 = asuint(mul_legacy(asfloat(0x3f7746e9u), asfloat(v32))); // 02ad0
        if (ex) v59 = asuint(fmad(asfloat(0x3e8483f4u), asfloat(v37), asfloat(v59))); // 02ad8
        if (ex) v68 = asuint(fmad(asfloat(0x3f88152fu), asfloat(v59), asfloat(v68))); // 02ae0
        if (ex) v59 = v29; // 02ae8
        if (ex) v59 = asuint(fmad(asfloat(0xbd3504f3u), asfloat(v34), asfloat(v59))); // 02aec
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v60), asfloat(v61)), 0.0f); v34 = asuint(_t.x); } // 02af4
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v60), asfloat(v61)), 0.0f); v60 = asuint(_t.x); } // 02b00
        if (ex) v61 = asuint(mul_legacy(asfloat(0x3f7746e9u), asfloat(v36))); // 02b0c
        if (ex) v61 = asuint(fmad(asfloat(0x3e8483f4u), asfloat(v33), fneg(asfloat(v61)))); // 02b14
        if (ex) v80 = asuint(fmad(asfloat(0x3f88152fu), asfloat(v61), asfloat(v80))); // 02b20
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v62), asfloat(v63)), 0.0f); v61 = asuint(_t.x); } // 02b28
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v62), asfloat(v63)), 0.0f); v62 = asuint(_t.x); } // 02b34
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v64), asfloat(v65)), 0.0f); v63 = asuint(_t.x); } // 02b40
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v64), asfloat(v65)), 0.0f); v64 = asuint(_t.x); } // 02b4c
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v66), asfloat(v67)), 0.0f); v65 = asuint(_t.x); } // 02b58
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v66), asfloat(v67)), 0.0f); v66 = asuint(_t.x); } // 02b64
        if (ex) { float4 _t = tex(e_0_360).SampleLevel(samp_2, float2(asfloat(v68), asfloat(v80)), 0.0f); v67 = asuint(_t.x); } // 02b70
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v68), asfloat(v80)), 0.0f); v68 = asuint(_t.x); } // 02b7c
        m30 = ex && (asfloat(v59) > asfloat(v50)); // 02b8c
        m18 = ex && (asfloat(v59) > asfloat(v48)); // 02b98
        if (ex) v59 = m30 ? 0x3f74afb1u : 0x0u; // 02ba0
        if (ex) v50 = asuint(mul_legacy(asfloat(v59), asfloat(v50))); // 02bac
        m28 = ex && (asfloat(v69) > asfloat(v49)); // 02bb4
        m16 = ex && (asfloat(v69) > asfloat(v45)); // 02bc0
        m26 = ex && (asfloat(v70) > asfloat(v47)); // 02bcc
        m14 = ex && (asfloat(v70) > asfloat(v46)); // 02bd8
        m24 = ex && (asfloat(v71) > asfloat(v52)); // 02be4
        if (ex) v69 = m28 ? 0x3f67a822u : 0x0u; // 02bec
        m12 = ex && (asfloat(v71) > asfloat(v51)); // 02bfc
        if (ex) v50 = asuint(fmad(asfloat(v69), asfloat(v49), asfloat(v50))); // 02c04
        if (ex) v49 = asuint(fadd(asfloat(v69), asfloat(v59))); // 02c08
        if (ex) v59 = m18 ? 0x3f74afb1u : 0x0u; // 02c0c
        if (ex) v69 = m16 ? 0x3f67a822u : 0x0u; // 02c18
        if (ex) v48 = asuint(mul_legacy(asfloat(v59), asfloat(v48))); // 02c24
        if (ex) v48 = asuint(fmad(asfloat(v69), asfloat(v45), asfloat(v48))); // 02c28
        if (ex) v45 = asuint(fadd(asfloat(v69), asfloat(v59))); // 02c2c
        if (ex) v59 = m26 ? 0x3f57ace6u : 0x0u; // 02c30
        if (ex) v50 = asuint(fmad(asfloat(v59), asfloat(v47), asfloat(v50))); // 02c3c
        if (ex) v47 = asuint(fadd(asfloat(v49), asfloat(v59))); // 02c40
        if (ex) v49 = m14 ? 0x3f57ace6u : 0x0u; // 02c44
        if (ex) v48 = asuint(fmad(asfloat(v49), asfloat(v46), asfloat(v48))); // 02c50
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v49))); // 02c54
        if (ex) { float4 _t = tex(e_0_420).SampleLevel(samp_2, float2(asfloat(v26), asfloat(v27)), 0.0f); v49 = asuint(_t.x); } // 02c58
        if (ex) v46 = m24 ? 0x3f453656u : 0x0u; // 02c64
        if (ex) v50 = asuint(fmad(asfloat(v46), asfloat(v52), asfloat(v50))); // 02c70
        if (ex) v46 = asuint(fadd(asfloat(v47), asfloat(v46))); // 02c74
        if (ex) v47 = m12 ? 0x3f453656u : 0x0u; // 02c78
        if (ex) v48 = asuint(fmad(asfloat(v47), asfloat(v51), asfloat(v48))); // 02c84
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v47))); // 02c88
        m22 = ex && (asfloat(v72) > asfloat(v53)); // 02c90
        m10 = ex && (asfloat(v72) > asfloat(v54)); // 02c9c
        m20 = ex && (asfloat(v73) > asfloat(v55)); // 02ca8
        vcc = ex && (asfloat(v73) > asfloat(v56)); // 02cb4
        m36 = ex && (asfloat(v74) > asfloat(v57)); // 02cbc
        if (ex) v47 = m22 ? 0x3f3090a1u : 0x0u; // 02cc4
        m32 = ex && (asfloat(v74) > asfloat(v58)); // 02cd4
        if (ex) v50 = asuint(fmad(asfloat(v47), asfloat(v53), asfloat(v50))); // 02cdc
        if (ex) v46 = asuint(fadd(asfloat(v46), asfloat(v47))); // 02ce0
        if (ex) v47 = m10 ? 0x3f3090a1u : 0x0u; // 02ce4
        if (ex) v48 = asuint(fmad(asfloat(v47), asfloat(v54), asfloat(v48))); // 02cf0
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v47))); // 02cf4
        if (ex) v47 = m20 ? 0x3f19f1b0u : 0x0u; // 02cf8
        if (ex) v50 = asuint(fmad(asfloat(v47), asfloat(v55), asfloat(v50))); // 02d04
        if (ex) v46 = asuint(fadd(asfloat(v46), asfloat(v47))); // 02d08
        if (ex) v47 = vcc ? 0x3f19f1b0u : 0x0u; // 02d0c
        if (ex) v48 = asuint(fmad(asfloat(v47), asfloat(v56), asfloat(v48))); // 02d18
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v47))); // 02d1c
        if (ex) v47 = m36 ? 0x3f018247u : 0x0u; // 02d20
        if (ex) v50 = asuint(fmad(asfloat(v47), asfloat(v57), asfloat(v50))); // 02d2c
        if (ex) v46 = asuint(fadd(asfloat(v46), asfloat(v47))); // 02d30
        if (ex) v47 = m32 ? 0x3f018247u : 0x0u; // 02d34
        if (ex) v48 = asuint(fmad(asfloat(v47), asfloat(v58), asfloat(v48))); // 02d40
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v47))); // 02d44
        m32 = ex && (asfloat(v75) > asfloat(v34)); // 02d4c
        m34 = ex && (asfloat(v75) > asfloat(v60)); // 02d58
        if (ex) v47 = m32 ? 0x3ecec542u : 0x0u; // 02d60
        if (ex) v50 = asuint(fmad(asfloat(v47), asfloat(v34), asfloat(v50))); // 02d6c
        if (ex) v34 = asuint(fadd(asfloat(v46), asfloat(v47))); // 02d70
        if (ex) v46 = m34 ? 0x3ecec542u : 0x0u; // 02d74
        m42 = ex && (asfloat(v76) > asfloat(v61)); // 02d84
        m44 = ex && (asfloat(v76) > asfloat(v62)); // 02d90
        m34 = ex && (asfloat(v77) > asfloat(v63)); // 02d9c
        if (ex) v48 = asuint(fmad(asfloat(v46), asfloat(v60), asfloat(v48))); // 02da4
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v46))); // 02da8
        if (ex) v46 = m42 ? 0x3e975a1eu : 0x0u; // 02dac
        m38 = ex && (asfloat(v78) > asfloat(v65)); // 02dbc
        m40 = ex && (asfloat(v79) > asfloat(v67)); // 02dc8
        if (ex) v50 = asuint(fmad(asfloat(v46), asfloat(v61), asfloat(v50))); // 02dd0
        if (ex) v34 = asuint(fadd(asfloat(v34), asfloat(v46))); // 02dd4
        if (ex) v46 = m34 ? 0x3e39de64u : 0x0u; // 02dd8
        if (ex) v50 = asuint(fmad(asfloat(v46), asfloat(v63), asfloat(v50))); // 02de4
        if (ex) v34 = asuint(fadd(asfloat(v34), asfloat(v46))); // 02de8
        if (ex) v46 = m38 ? 0x3d7d5090u : 0x0u; // 02dec
        if (ex) v50 = asuint(fmad(asfloat(v46), asfloat(v65), asfloat(v50))); // 02df8
        if (ex) v34 = asuint(fadd(asfloat(v34), asfloat(v46))); // 02dfc
        if (ex) v46 = m40 ? 0xbd8152f0u : 0x0u; // 02e00
        if (ex) v50 = asuint(fmad(asfloat(v46), asfloat(v67), asfloat(v50))); // 02e0c
        if (ex) v34 = asuint(fadd(asfloat(v34), asfloat(v46))); // 02e10
        if (ex) v46 = m44 ? 0x3e975a1eu : 0x0u; // 02e14
        m44 = ex && (asfloat(v77) > asfloat(v64)); // 02e20
        if (ex) v48 = asuint(fmad(asfloat(v46), asfloat(v62), asfloat(v48))); // 02e28
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v46))); // 02e2c
        if (ex) v46 = asuint(vmax(asfloat(0x3727c5acu), asfloat(v34))); // 02e30
        if (ex) v47 = m44 ? 0x3e39de64u : 0x0u; // 02e38
        m44 = ex && ((0.0f < asfloat(v34)) || (0.0f > asfloat(v34))); // 02e44
        if (ex) v34 = asuint(rcp_(asfloat(v30))); // 02e4c
        if (ex) v48 = asuint(fmad(asfloat(v47), asfloat(v64), asfloat(v48))); // 02e50
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v47))); // 02e54
        if (ex) v46 = asuint(rcp_(asfloat(v46))); // 02e58
        if (ex) v46 = asuint(fmad(asfloat(v50), fneg(asfloat(v46)), asfloat(v29))); // 02e5c
        if (ex) v46 = asuint(mul_legacy(asfloat(v46), asfloat(v31))); // 02e64
        if (ex) v46 = m44 ? v46 : 0x0u; // 02e68
        m44 = ex && (asfloat(v78) > asfloat(v66)); // 02e70
        if (ex) v34 = asuint(saturate(mul_legacy(asfloat(v46), asfloat(v34)))); // 02e78
        if (ex) v46 = m44 ? 0x3d7d5090u : 0x0u; // 02e80
        if (ex) v34 = asuint(vmax(asfloat(0x3d000000u), asfloat(v34))); // 02e8c
        if (ex) v48 = asuint(fmad(asfloat(v46), asfloat(v66), asfloat(v48))); // 02e94
        if (ex) v45 = asuint(fadd(asfloat(v45), asfloat(v46))); // 02e98
        if (ex) v47 = asuint(mul_legacy(asfloat(v34), asfloat(v34))); // 02e9c
        if (ex) v50 = asuint(vmin(asfloat(0x3affffffu), asfloat(v47))); // 02ea0
        if (ex) v46 = asuint(vmin(asfloat(0x3eb5f683u), asfloat(v47))); // 02ea8
        if (ex) v50 = asuint(saturate(fadd(asfloat(0xba800000u), asfloat(v50)))); // 02eb0
        if (ex) v46 = asuint(saturate(fadd(asfloat(0xbe79ffffu), asfloat(v46)))); // 02ebc
        if (ex) v50 = m30 ? 0x0u : v50; // 02ec8
        if (ex) v46 = m32 ? 0x0u : v46; // 02ed0
        m32 = ex; // 02ed8
        if (ex) v44 = asuint(fadd(asfloat(v50), asfloat(v44))); // 02edc
        if (ex) v50 = asuint(vmin(asfloat(0x3c1425eeu), asfloat(v47))); // 02ee0
        if (ex) v50 = asuint(saturate(fadd(asfloat(0xbaffffffu), asfloat(v50)))); // 02ee8
        if (ex) v50 = m28 ? 0x0u : v50; // 02ef4
        if (ex) v44 = asuint(fadd(asfloat(v44), asfloat(v50))); // 02efc
        if (ex) v50 = asuint(vmin(asfloat(0x3ccb425eu), asfloat(v47))); // 02f00
        if (ex) v50 = asuint(saturate(fadd(asfloat(0xbc1425eeu), asfloat(v50)))); // 02f08
        if (ex) v50 = m26 ? 0x0u : v50; // 02f14
        if (ex) v44 = asuint(fadd(asfloat(v44), asfloat(v50))); // 02f1c
        if (ex) v50 = asuint(vmin(asfloat(0x3d580000u), asfloat(v47))); // 02f20
        if (ex) v50 = asuint(saturate(fadd(asfloat(0xbccb425eu), asfloat(v50)))); // 02f28
        if (ex) v50 = m24 ? 0x0u : v50; // 02f34
        if (ex) v44 = asuint(fadd(asfloat(v44), asfloat(v50))); // 02f3c
        if (ex) v50 = asuint(vmin(asfloat(0x3dc52f69u), asfloat(v47))); // 02f40
        if (ex) v50 = asuint(saturate(fadd(asfloat(0xbd580000u), asfloat(v50)))); // 02f48
        if (ex) v50 = m22 ? 0x0u : v50; // 02f54
        if (ex) v44 = asuint(fadd(asfloat(v44), asfloat(v50))); // 02f5c
        if (ex) v50 = asuint(vmin(asfloat(0x3e22bda2u), asfloat(v47))); // 02f60
        if (ex) v50 = asuint(saturate(fadd(asfloat(0xbdc52f69u), asfloat(v50)))); // 02f68
        if (ex) v50 = m20 ? 0x0u : v50; // 02f74
        m20 = ex && (asfloat(v79) > asfloat(v68)); // 02f80
        if (ex) v44 = asuint(fadd(asfloat(v44), asfloat(v50))); // 02f88
        if (ex) v50 = asuint(vmin(asfloat(0x3e79ffffu), asfloat(v47))); // 02f8c
        if (ex) v51 = m20 ? 0xbd8152f0u : 0x0u; // 02f94
        if (ex) v50 = asuint(saturate(fadd(asfloat(0xbe22bda2u), asfloat(v50)))); // 02fa0
        if (ex) v52 = asuint(fadd(asfloat(v45), asfloat(v51))); // 02fac
        if (ex) v48 = asuint(fmad(asfloat(v51), asfloat(v68), asfloat(v48))); // 02fb0
        if (ex) v51 = asuint(vmin(asfloat(0x3f2b8001u), asfloat(v47))); // 02fb4
        if (ex) v50 = m36 ? 0x0u : v50; // 02fbc
        m20 = ex && ((0.0f < asfloat(v52)) || (0.0f > asfloat(v52))); // 02fc4
        if (ex) v51 = asuint(saturate(fadd(asfloat(0xbefe097cu), asfloat(v51)))); // 02fcc
        if (ex) v44 = asuint(fadd(asfloat(v44), asfloat(v50))); // 02fd8
        if (ex) v50 = asuint(vmin(asfloat(0x3efe097cu), asfloat(v47))); // 02fdc
        if (ex) v51 = m34 ? 0x0u : v51; // 02fe4
        if (ex) v44 = asuint(fadd(asfloat(v44), asfloat(v46))); // 02fec
        if (ex) v45 = asuint(saturate(fadd(asfloat(0xbeb5f683u), asfloat(v50)))); // 02ff0
        if (ex) v50 = asuint(vmax(asfloat(0x3727c5acu), asfloat(v52))); // 02ffc
        if (ex) v46 = asuint(vmin(asfloat(0x3f615096u), asfloat(v47))); // 03004
        if (ex) v45 = m42 ? 0x0u : v45; // 0300c
        if (ex) v50 = asuint(rcp_(asfloat(v50))); // 03014
        if (ex) v46 = asuint(saturate(fadd(asfloat(0xbf2b8001u), asfloat(v46)))); // 03018
        if (ex) v44 = asuint(fadd(asfloat(v44), asfloat(v45))); // 03024
        if (ex) v45 = asuint(vmin(asfloat(0x3f90ad07u), asfloat(v47))); // 03028
        if (ex) v46 = m38 ? 0x0u : v46; // 03030
        if (ex) v44 = asuint(fadd(asfloat(v44), asfloat(v51))); // 03038
        if (ex) v45 = asuint(saturate(fadd(asfloat(0xbf615096u), asfloat(v45)))); // 0303c
        if (ex) v48 = asuint(fmad(asfloat(v48), fneg(asfloat(v50)), asfloat(v29))); // 03048
        if (ex) v50 = asuint(rcp_(asfloat(v47))); // 03050
        if (ex) v46 = asuint(fadd(asfloat(v44), asfloat(v46))); // 03054
        if (ex) v45 = m40 ? 0x0u : v45; // 03058
        if (ex) v31 = asuint(mul_legacy(asfloat(v48), asfloat(v31))); // 03060
        if (ex) v44 = 0x3f800000u; // 03064
        if (ex) v46 = asuint(fadd(asfloat(v46), asfloat(v45))); // 03068
        if (ex) v47 = m20 ? v31 : 0x0u; // 0306c
        if (ex) v45 = v44; // 03074
        if (ex) v31 = asuint(mul_legacy(asfloat(v46), asfloat(v50))); // 03078
        if (ex) v46 = v44; // 0307c
        ex = ex && (asfloat(v29) > asfloat(v49)); // 03084
        j_03130 = j_03130 || (!ex); live = !(!ex); // 03088
    }
    if (live) {
        s28 = 0x92u; // 03094
        s29 = 0xc00000u; // 03098
        s30 = 0x14500000u; // 030a0
        s31 = 0x0u; // 030a8
        if (ex) { float4 _t = tex(e_0_3e0).SampleLevel(samp_1, float2(asfloat(v38), asfloat(v39)), asfloat(v29)); v44 = asuint(_t.x); v45 = asuint(_t.y); v46 = asuint(_t.z); } // 030b0
        if (ex) { float4 _t = tex(e_0_3e0).SampleLevel(samp_1, float2(asfloat(v41), asfloat(v40)), asfloat(v29)); v38 = asuint(_t.x); v39 = asuint(_t.y); v40 = asuint(_t.z); } // 030bc
        if (ex) { float4 _t = tex(e_0_3e0).SampleLevel(samp_1, float2(asfloat(v42), asfloat(v43)), asfloat(v29)); v41 = asuint(_t.x); v42 = asuint(_t.y); v43 = asuint(_t.z); } // 030c8
        if (ex) v29 = asuint(fadd(asfloat(v38), asfloat(v44))); // 030d8
        if (ex) v38 = asuint(fadd(asfloat(v39), asfloat(v45))); // 030dc
        if (ex) v39 = asuint(fadd(asfloat(v40), asfloat(v46))); // 030e0
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v41))); // 030e8
        if (ex) v38 = asuint(fadd(asfloat(v38), asfloat(v42))); // 030ec
        if (ex) v39 = asuint(fadd(asfloat(v39), asfloat(v43))); // 030f0
        if (ex) v29 = asuint(fmad(asfloat(0x3eaaaaabu), asfloat(v29), -1.0f)); // 030f4
        if (ex) v38 = asuint(fmad(asfloat(0x3eaaaaabu), asfloat(v38), -1.0f)); // 03100
        if (ex) v39 = asuint(fmad(asfloat(0x3eaaaaabu), asfloat(v39), -1.0f)); // 0310c
        if (ex) v44 = asuint(fmad(asfloat(v29), asfloat(v35), 1.0f)); // 03118
        if (ex) v45 = asuint(fmad(asfloat(v38), asfloat(v35), 1.0f)); // 03120
        if (ex) v46 = asuint(fmad(asfloat(v39), asfloat(v35), 1.0f)); // 03128
    }
    live = live || j_03130; // 03130
    if (live) {
        ex = m32; // 03130
        if (ex) v29 = asuint(mul_legacy(asfloat(0x3f5db3d7u), asfloat(v37))); // 0313c
        if (ex) v38 = asuint(mul_legacy(asfloat(0x3f5db3d7u), asfloat(v33))); // 03144
        if (ex) v41 = v36; // 0314c
        if (ex) v39 = v27; // 03150
        if (ex) v40 = v26; // 03154
        if (ex) v29 = asuint(fmad(asfloat(0xbf000001u), asfloat(v32), fneg(asfloat(v29)))); // 03158
        if (ex) v38 = asuint(fmad(asfloat(0x3f000001u), asfloat(v36), fneg(asfloat(v38)))); // 03164
        if (ex) v43 = asuint(mul_legacy(asfloat(0x3f000004u), asfloat(v36))); // 03170
        if (ex) v41 = asuint(fmad(asfloat(0xb4b5563du), asfloat(v33), asfloat(v41))); // 03178
        if (ex) v42 = v27; // 03180
        if (ex) v48 = asuint(mul_legacy(asfloat(0x3f000004u), asfloat(v32))); // 03184
        if (ex) v40 = asuint(fmad(asfloat(0x3e000000u), asfloat(v29), asfloat(v40))); // 0318c
        if (ex) v49 = v26; // 03194
        if (ex) v50 = asuint(fmad(asfloat(0xb4b5563du), asfloat(v37), fneg(asfloat(v32)))); // 03198
        if (ex) v39 = asuint(fmad(asfloat(0x3e000000u), asfloat(v38), asfloat(v39))); // 031a4
        s31 = 0x0u; // 031ac
        s30 = 0x14000000u; // 031b0
        s29 = 0xc00000u; // 031b4
        s28 = 0x92u; // 031bc
        if (ex) v51 = asuint(mul_legacy(asfloat(0x3f00000cu), asfloat(v36))); // 031c0
        if (ex) v52 = asuint(mul_legacy(asfloat(0x3f00000cu), asfloat(v32))); // 031c8
        if (ex) v49 = asuint(fmad(asfloat(0x3e89b4c0u), asfloat(v50), asfloat(v49))); // 031d0
        if (ex) v29 = asuint(fmad(asfloat(0x3f5db3d5u), asfloat(v37), fneg(asfloat(v48)))); // 031d8
        if (ex) v48 = v26; // 031e4
        if (ex) v43 = asuint(fmad(asfloat(0x3f5db3d5u), asfloat(v33), asfloat(v43))); // 031e8
        if (ex) v50 = v27; // 031f0
        if (ex) v42 = asuint(fmad(asfloat(0x3e89b4c0u), asfloat(v41), asfloat(v42))); // 031f4
        if (ex) { float4 _t = tex(e_0_3e0).SampleLevel(samp_2, float2(asfloat(v40), asfloat(v39)), 0.0f); v38 = asuint(_t.x); v39 = asuint(_t.y); v40 = asuint(_t.z); } // 03200
        if (ex) v55 = v32; // 0320c
        if (ex) v48 = asuint(fmad(asfloat(0x3ee41c45u), asfloat(v29), asfloat(v48))); // 03210
        if (ex) v50 = asuint(fmad(asfloat(0x3ee41c45u), asfloat(v43), asfloat(v50))); // 03218
        if (ex) { float4 _t = tex(e_0_3e0).SampleLevel(samp_2, float2(asfloat(v49), asfloat(v42)), 0.0f); v41 = asuint(_t.x); v42 = asuint(_t.y); v43 = asuint(_t.z); } // 03220
        if (ex) v52 = asuint(fmad(asfloat(0x3f5db3d1u), asfloat(v37), asfloat(v52))); // 0322c
        if (ex) v53 = v26; // 03234
        if (ex) v51 = asuint(fmad(asfloat(0x3f5db3d1u), asfloat(v33), fneg(asfloat(v51)))); // 03238
        if (ex) v54 = v27; // 03244
        if (ex) v29 = asuint(mul_legacy(asfloat(0x3f5db3d0u), asfloat(v33))); // 03248
        if (ex) v55 = asuint(fmad(asfloat(0x33800addu), asfloat(v37), asfloat(v55))); // 03250
        if (ex) v56 = v26; // 03258
        if (ex) v37 = asuint(mul_legacy(asfloat(0x3f5db3d0u), asfloat(v37))); // 0325c
        if (ex) v57 = v27; // 03264
        if (ex) v33 = asuint(fmad(asfloat(0x33800addu), asfloat(v33), fneg(asfloat(v36)))); // 03268
        if (ex) v54 = asuint(fmad(asfloat(0x3f2646e1u), asfloat(v51), asfloat(v54))); // 03274
        if (ex) v53 = asuint(fmad(asfloat(0x3f2646e1u), asfloat(v52), asfloat(v53))); // 0327c
        if (ex) { float4 _t = tex(e_0_3e0).SampleLevel(samp_2, float2(asfloat(v48), asfloat(v50)), 0.0f); v48 = asuint(_t.x); v49 = asuint(_t.y); v50 = asuint(_t.z); } // 03284
        if (ex) v32 = asuint(fmad(asfloat(0x3f00000du), asfloat(v32), fneg(asfloat(v37)))); // 03290
        if (ex) v29 = asuint(fmad(asfloat(0xbf00000du), asfloat(v36), fneg(asfloat(v29)))); // 0329c
        if (ex) v57 = asuint(fmad(asfloat(0x3f60ad1eu), asfloat(v33), asfloat(v57))); // 032a8
        if (ex) v56 = asuint(fmad(asfloat(0x3f60ad1eu), asfloat(v55), asfloat(v56))); // 032b0
        if (ex) { float4 _t = tex(e_0_3e0).SampleLevel(samp_2, float2(asfloat(v53), asfloat(v54)), 0.0f); v51 = asuint(_t.x); v52 = asuint(_t.y); v53 = asuint(_t.z); } // 032b8
        if (ex) v26 = asuint(fmad(asfloat(0x3f905430u), asfloat(v32), asfloat(v26))); // 032c4
        if (ex) v27 = asuint(fmad(asfloat(0x3f905430u), asfloat(v29), asfloat(v27))); // 032cc
        if (ex) v35 = asuint(mul_legacy(asfloat(v31), asfloat(v35))); // 032d4
        if (ex) { float4 _t = tex(e_0_3e0).SampleLevel(samp_2, float2(asfloat(v56), asfloat(v57)), 0.0f); v54 = asuint(_t.x); v55 = asuint(_t.y); v56 = asuint(_t.z); } // 032d8
        if (ex) { float4 _t = tex(e_0_3e0).SampleLevel(samp_2, float2(asfloat(v26), asfloat(v27)), 0.0f); v57 = asuint(_t.x); v58 = asuint(_t.y); v59 = asuint(_t.z); } // 032e4
        if (ex) v26 = asuint(rcp_(asfloat(v30))); // 032f0
        if (ex) v31 = m8 ? v35 : v31; // 032f4
        if (ex) v35 = 0x40400000u; // 032fc
        if (ex) v35 = asuint(vmad(-2.0f, asfloat(v31), asfloat(v35))); // 03304
        if (ex) v26 = asuint(saturate(mul_legacy(asfloat(v47), asfloat(v26)))); // 03308
        if (ex) v26 = asuint(vmax(asfloat(0x3d000000u), asfloat(v26))); // 03310
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v26))); // 03318
        if (ex) v27 = asuint(vmin(asfloat(0x3c800000u), asfloat(v26))); // 0331c
        if (ex) v29 = asuint(vmin(asfloat(0x3d9425eau), asfloat(v26))); // 03324
        if (ex) v30 = asuint(vmin(asfloat(0x3e4b425eu), asfloat(v26))); // 0332c
        if (ex) v37 = asuint(vmin(asfloat(0x3ed7ffffu), asfloat(v26))); // 03334
        if (ex) v27 = asuint(saturate(fadd(asfloat(0xba800000u), asfloat(v27)))); // 0333c
        if (ex) v29 = asuint(saturate(fadd(asfloat(0xbc800000u), asfloat(v29)))); // 03348
        if (ex) v30 = asuint(saturate(fadd(asfloat(0xbd9425eau), asfloat(v30)))); // 03354
        if (ex) v37 = asuint(saturate(fadd(asfloat(0xbe4b425eu), asfloat(v37)))); // 03360
        if (ex) v33 = asuint(mul_legacy(asfloat(v27), asfloat(v39))); // 03370
        if (ex) v36 = asuint(mul_legacy(asfloat(v27), asfloat(v38))); // 03374
        if (ex) v32 = asuint(mul_legacy(asfloat(v27), asfloat(v40))); // 03378
        if (ex) v39 = asuint(mul_legacy(asfloat(v29), asfloat(v42))); // 03380
        if (ex) v40 = asuint(mul_legacy(asfloat(v29), asfloat(v43))); // 03384
        if (ex) v36 = m18 ? v36 : v27; // 03388
        if (ex) v33 = m18 ? v33 : v27; // 03390
        if (ex) v27 = m18 ? v32 : v27; // 03398
        if (ex) v38 = asuint(mul_legacy(asfloat(v29), asfloat(v41))); // 033a0
        if (ex) v32 = asuint(vmin(asfloat(0x3f452f6au), asfloat(v26))); // 033a4
        if (ex) v36 = asuint(fmad(asfloat(0x3a800000u), asfloat(v44), asfloat(v36))); // 033ac
        if (ex) v33 = asuint(fmad(asfloat(0x3a800000u), asfloat(v45), asfloat(v33))); // 033b4
        if (ex) v39 = m16 ? v39 : v29; // 033bc
        if (ex) v40 = m16 ? v40 : v29; // 033c4
        if (ex) v29 = m16 ? v38 : v29; // 033cc
        if (ex) v27 = asuint(fmad(asfloat(0x3a800000u), asfloat(v46), asfloat(v27))); // 033d4
        if (ex) v42 = asuint(mul_legacy(asfloat(v30), asfloat(v49))); // 033e0
        if (ex) v43 = asuint(mul_legacy(asfloat(v30), asfloat(v48))); // 033e4
        if (ex) v41 = asuint(mul_legacy(asfloat(v30), asfloat(v50))); // 033e8
        if (ex) v38 = asuint(vmin(asfloat(0x3fa2bda3u), asfloat(v26))); // 033ec
        if (ex) v29 = asuint(fadd(asfloat(v36), asfloat(v29))); // 033f4
        if (ex) v44 = asuint(mul_legacy(asfloat(v37), asfloat(v51))); // 033fc
        if (ex) v45 = asuint(mul_legacy(asfloat(v37), asfloat(v52))); // 03400
        if (ex) v43 = m14 ? v43 : v30; // 03404
        if (ex) v42 = m14 ? v42 : v30; // 0340c
        if (ex) v32 = asuint(saturate(fadd(asfloat(0xbed7ffffu), asfloat(v32)))); // 03414
        if (ex) v33 = asuint(fadd(asfloat(v33), asfloat(v39))); // 03420
        if (ex) v27 = asuint(fadd(asfloat(v27), asfloat(v40))); // 03424
        if (ex) v30 = m14 ? v41 : v30; // 03428
        if (ex) v46 = asuint(mul_legacy(asfloat(v37), asfloat(v53))); // 03430
        if (ex) v39 = asuint(mul_legacy(asfloat(v32), asfloat(v55))); // 03438
        if (ex) v40 = asuint(mul_legacy(asfloat(v32), asfloat(v54))); // 0343c
        if (ex) v36 = asuint(saturate(fadd(asfloat(0xbf452f6au), asfloat(v38)))); // 03440
        if (ex) v27 = asuint(fadd(asfloat(v27), asfloat(v30))); // 0344c
        if (ex) v30 = asuint(fadd(asfloat(v33), asfloat(v42))); // 03450
        if (ex) v41 = m12 ? v46 : v37; // 03454
        if (ex) v45 = m12 ? v45 : v37; // 0345c
        if (ex) v44 = m12 ? v44 : v37; // 03464
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v43))); // 0346c
        if (ex) v38 = asuint(mul_legacy(asfloat(v32), asfloat(v56))); // 03470
        if (ex) v37 = asuint(mul_legacy(asfloat(v31), asfloat(v31))); // 03474
        if (ex) v31 = asuint(mul_legacy(asfloat(v36), asfloat(v57))); // 0347c
        if (ex) v33 = asuint(mul_legacy(asfloat(v36), asfloat(v58))); // 03480
        if (ex) v42 = asuint(mul_legacy(asfloat(v36), asfloat(v59))); // 03484
        if (ex) v40 = m10 ? v40 : v32; // 03488
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v44))); // 03490
        if (ex) v39 = m10 ? v39 : v32; // 03494
        if (ex) v30 = asuint(fadd(asfloat(v30), asfloat(v45))); // 0349c
        if (ex) v32 = m10 ? v38 : v32; // 034a0
        if (ex) v27 = asuint(fadd(asfloat(v27), asfloat(v41))); // 034a8
        if (ex) v35 = asuint(fmad(asfloat(v37), asfloat(v35), fneg(asfloat(v37)))); // 034ac
        if (ex) v26 = asuint(rcp_(asfloat(v26))); // 034b4
        if (ex) v38 = vcc ? v42 : v36; // 034b8
        if (ex) v33 = vcc ? v33 : v36; // 034bc
        if (ex) v27 = asuint(fadd(asfloat(v27), asfloat(v32))); // 034c0
        if (ex) v30 = asuint(fadd(asfloat(v30), asfloat(v39))); // 034c4
        if (ex) v31 = vcc ? v31 : v36; // 034c8
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v40))); // 034cc
        if (ex) v32 = asuint(saturate(mul_legacy(asfloat(0x40400000u), asfloat(v34)))); // 034d0
        if (ex) v28 = asuint(mul_legacy(asfloat(v35), asfloat(v28))); // 034dc
        if (ex) v30 = asuint(fadd(asfloat(v30), asfloat(v33))); // 034e0
        if (ex) v27 = asuint(fadd(asfloat(v27), asfloat(v38))); // 034e4
        if (ex) v29 = asuint(fadd(asfloat(v29), asfloat(v31))); // 034e8
        if (ex) v37 = asuint(fmad(asfloat(v28), asfloat(v32), asfloat(v37))); // 034ec
        if (ex) v47 = asuint(mul_legacy(asfloat(v30), asfloat(v26))); // 034f0
        if (ex) v45 = asuint(mul_legacy(asfloat(v27), asfloat(v26))); // 034f4
        if (ex) v46 = asuint(mul_legacy(asfloat(v29), asfloat(v26))); // 034f8
    }
    live = live || j_034fc; // 034fc
    if (live) {
        ex = m46; // 034fc
        if (ex) v38 = 0x1u; // 03500
    }
    live = live || j_03508; // 03508
    if (live) {
        if (ex) v26 = 0x3f800000u; // 03508
        if (ex) v27 = 0x0u; // 0350c
        vcc = ex && m82; scc = vcc; // 03510
        j_03564 = j_03564 || (!vcc); live = !(!vcc); // 03514
    }
    if (live) {
        if (ex) v13 = asuint(vmin(vmin(asfloat(v13), asfloat(v14)), asfloat(v15))); // 03518
        if (ex) v14 = asuint(int(asfloat(s57))); // 03520
        if (ex) v13 = asuint(vmin(1.0f, asfloat(v13))); // 03524
        s8 = v14; // 03528
        if (ex) v14 = asuint(vmin(asfloat(v13), asfloat(v18))); // 0352c
        scc = (s8 == 0x3u); // 03530
        m8 = scc ? ex : false; // 03534
        if (ex) v13 = m8 ? v13 : v14; // 03538
        s8 = 0x41855556u; // 03540
        if (ex) v14 = asuint(saturate(fmad(asfloat(v13), asfloat(s8), asfloat(0xc0e00000u)))); // 03548
        if (ex) v26 = asuint(saturate(fmad(asfloat(v13), asfloat(s8), asfloat(0xc0c00000u)))); // 03554
        if (ex) v27 = asuint(mul_legacy(asfloat(v14), asfloat(v14))); // 03560
    }
    live = live || j_03564; // 03564
    if (live) {
        if (ex) v18 = asuint(saturate(fadd(asfloat(v27), asfloat(v37)))); // 03564
        if (ex) v28 = asuint(saturate(fadd(asfloat(v27), 1.0f))); // 0356c
        if (ex) v13 = asuint(saturate(fadd(asfloat(v27), asfloat(v46)))); // 03574
        if (ex) v14 = asuint(saturate(fadd(asfloat(v27), asfloat(v47)))); // 0357c
        if (ex) v15 = asuint(saturate(fadd(asfloat(v27), asfloat(v45)))); // 03584
        if (ex) v30 = asuint(mul_legacy(asfloat(v28), asfloat(v18))); // 0358c
    }
    live = live || j_03590; // 03590
    if (live) {
        vcc = ex && (0x0u != v38); // 03590
        if (ex) v18 = vcc ? 0xffffffffu : 0x0u; // 03594
        { bool _t = m2; m2 = ex; ex = ex && _t; scc = ex; } // 0359c
        j_035ec = j_035ec || (!ex); live = !(!ex); // 035a0
    }
    if (live) {
        { uint2 _w = raw_const(e_1_0, sh_1_0, 272u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s8 = _q0.x; s9 = _q0.y; s10 = _q0.z; s11 = _q0.w; } // 035b0
        if (ex) v27 = asuint(mul_legacy(asfloat(s9), asfloat(v7))); // 035bc
        if (ex) v27 = asuint(fmad(asfloat(s8), asfloat(v6), asfloat(v27))); // 035c0
        if (ex) v27 = asuint(fmad(asfloat(s10), asfloat(v5), asfloat(v27))); // 035c4
        if (ex) v27 = asuint(saturate(mul_legacy(asfloat(0x40a00000u), asfloat(v27)))); // 035c8
        if (ex) v28 = asuint(vmad(-2.0f, asfloat(v27), asfloat(0x40400000u))); // 035d4
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v27))); // 035dc
        if (ex) v27 = asuint(saturate(fmad(fneg(asfloat(v27)), asfloat(v28), 1.0f))); // 035e0
        if (ex) v30 = asuint(mul_legacy(asfloat(v27), asfloat(v30))); // 035e8
    }
    live = live || j_035ec; // 035ec
    if (live) {
        ex = m2; // 035ec
        if (ex) v20 = asuint(mul_legacy(asfloat(v30), asfloat(v20))); // 035f0
        vcc = ex && (asfloat(0x38d1b717u) < asfloat(v30)); // 035f4
        m28 = ex; // 035fc
        if (ex) v20 = vcc ? v20 : v30; // 03600
        ex = ex && (asfloat(0x38d1b717u) < asfloat(v20)); // 03604
        j_055ec = j_055ec || (!ex); live = !(!ex); // 0360c
    }
    if (live) {
        if (ex) v26 = asuint(fsub(1.0f, asfloat(v26))); // 03610
        vcc = ex && (!m76); scc = vcc; // 03614
        j_039a4 = j_039a4 || (!vcc); live = !(!vcc); // 03618
    }
    if (live) {
        if (ex) v27 = m78 ? 0x0u : v26; // 03624
        scc = (s69 == 0x0u); // 0362c
        j_039ac = j_039ac || (!scc); live = !(!scc); // 03630
    }
    if (live) {
        { uint2 _w = raw_const(e_0_140, sh_0_140, 1532u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint2 _q0 = _b.Load2(_o + 0u); s2 = _q0.x; s3 = _q0.y; } // 03640
        if (ex) v28 = s2 + v22; // 0364c
        if (ex) v29 = s3 + v21; // 03650
        m2 = ex; // 03654
        if (ex) v28 = asuint(float(v28)); // 03658
        if (ex) v29 = asuint(float(v29)); // 0365c
        if (ex) v28 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v28))); // 03660
        if (ex) v29 = asuint(mul_legacy(asfloat(0x3eaaaaabu), asfloat(v29))); // 03668
        if (ex) v30 = asuint(fract_(asfloat(v28))); // 03670
        vcc = ex && (asfloat(v28) >= fneg(asfloat(v28))); // 03674
        if (ex) v28 = vcc ? v30 : (v30 ^ 0x80000000u); // 0367c
        if (ex) v30 = asuint(fract_(asfloat(v29))); // 03684
        vcc = ex && (asfloat(v29) >= fneg(asfloat(v29))); // 03688
        if (ex) v28 = asuint(mul_legacy(asfloat(0x40400000u), asfloat(v28))); // 03690
        if (ex) v29 = vcc ? v30 : (v30 ^ 0x80000000u); // 03698
        if (ex) v28 = asuint(fmad(asfloat(0x41100000u), asfloat(v29), asfloat(v28))); // 036a0
        if (ex) v28 = asuint(int(asfloat(v28))); // 036a8
        if (ex) v28 = s58 + v28; // 036ac
        if (ex) v29 = v28 % 9u; // 036b0-036c8 exact 32-bit mod 9 (no Int64Ops)
        if (ex) v28 = 0x3f666666u; // 036cc
        ex = ex && (0x0u != v29); // 036d4
        if (ex) v28 = (v29 << (0x2u & 31u)) + 0x1cu; // 036d8
        if (ex) v28 = 0x1cu & v28; // 036e0
        if (ex) v28 = bfe_u32(0x18476352u, v28, 0x4u); // 036e4
        if (ex) v28 = asuint(float(v28 & 255u)); // 036f0
        if (ex) v28 = asuint(mul_legacy(asfloat(0x3dcccccdu), asfloat(v28))); // 036f4
        ex = m2; // 036fc
        if (ex) v29 = asuint(mul_legacy(0.5f, asfloat(v28))); // 03700
        if (ex) v30 = asuint(float(v22)); // 03704
        if (ex) v22 = v22 >> (0x1u & 31u); // 03710
        if (ex) v29 = asuint(trunc_(asfloat(v29))); // 03714
        if (ex) v32 = v30; // 03718
        if (ex) v34 = v30; // 0371c
        if (ex) v28 = asuint(fmad(asfloat(v28), 0.5f, fneg(asfloat(v29)))); // 03720
        if (ex) v29 = asuint(float(v21)); // 03728
        if (ex) v21 = v21 >> (0x1u & 31u); // 0372c
        if (ex) v31 = asuint(sin_turns(asfloat(v28))); // 03730
        if (ex) v33 = v29; // 03734
        if (ex) v35 = v29; // 03738
        if (ex) v28 = asuint(cos_turns(asfloat(v28))); // 0373c
        if (ex) v34 = asuint(fmad(asfloat(0x3f866666u), asfloat(v31), asfloat(v34))); // 03740
        if (ex) v33 = asuint(fmad(asfloat(0x3f866666u), asfloat(v31), asfloat(v33))); // 03748
        if (ex) v29 = asuint(fmad(asfloat(0xbf866666u), asfloat(v31), asfloat(v29))); // 03750
        if (ex) v35 = asuint(fmad(asfloat(0x3f866666u), asfloat(v28), asfloat(v35))); // 03758
        if (ex) v32 = asuint(fmad(asfloat(0xbf866666u), asfloat(v28), asfloat(v32))); // 03760
        if (ex) v30 = asuint(fmad(asfloat(0x3f866666u), asfloat(v28), asfloat(v30))); // 03768
        if (ex) v31 = uint(asfloat(v33)); // 03770
        if (ex) v29 = uint(asfloat(v29)); // 03774
        if (ex) v33 = uint(asfloat(v35)); // 03778
        if (ex) v28 = uint(asfloat(v32)); // 0377c
        if (ex) v32 = uint(asfloat(v34)); // 03780
        if (ex) v30 = uint(asfloat(v30)); // 03784
        if (ex) v31 = v31 >> (0x1u & 31u); // 03788
        if (ex) v33 = v33 >> (0x1u & 31u); // 0378c
        if (ex) v28 = v28 >> (0x1u & 31u); // 03790
        if (ex) v32 = v32 >> (0x1u & 31u); // 03794
        if (ex) v29 = v29 >> (0x1u & 31u); // 03798
        if (ex) v30 = v30 >> (0x1u & 31u); // 0379c
        if (ex) { float4 _t = tex(list_word(0u, 0x6a0u)).Load(int3(uint2(v28, v31), 0)); v34 = asuint(_t.x); } // 037a4
        if (ex) { float4 _t = tex(list_word(0u, 0x6a0u)).Load(int3(uint2(v32, v33), 0)); v35 = asuint(_t.x); } // 037b0
        if (ex) { float4 _t = tex(list_word(0u, 0x6a0u)).Load(int3(uint2(v30, v29), 0)); v36 = asuint(_t.x); } // 037bc
        if (ex) { float4 _t = tex(list_word(0u, 0x6a0u)).Load(int3(uint2(v28, v29), 0)); v37 = asuint(_t.x); } // 037c8
        if (ex) { uint4 _t = tex_u(e_0_6e0).Load(int3(uint2(v32, v33), 0)); v32 = _t.x; } // 037d4
        if (ex) { uint4 _t = tex_u(e_0_6e0).Load(int3(uint2(v28, v31), 0)); v31 = _t.x; } // 037e0
        if (ex) { uint4 _t = tex_u(e_0_6e0).Load(int3(uint2(v30, v29), 0)); v30 = _t.x; } // 037ec
        if (ex) { uint4 _t = tex_u(e_0_6e0).Load(int3(uint2(v28, v29), 0)); v28 = _t.x; } // 037f8
        if (ex) { uint4 _t = tex_u(e_0_6e0).Load(int3(uint2(v22, v21), 0)); v21 = _t.x; } // 03804
        if (ex) v29 = asuint(rcp_(abs(asfloat(v34)))); // 03814
        if (ex) v22 = asuint(rcp_(abs(asfloat(v35)))); // 03820
        if (ex) v35 = asuint(float(v32 & 255u)); // 0382c
        if (ex) v32 = bfe_u32(v32, 0xdu, 0x1u); // 03830
        if (ex) v38 = bfe_u32(v28, 0xdu, 0x1u); // 0383c
        if (ex) v33 = asuint(rcp_(abs(asfloat(v36)))); // 03844
        if (ex) v29 = asuint(fmad(fneg(abs(asfloat(v25))), asfloat(v29), 1.0f)); // 0384c
        if (ex) v36 = bfe_u32(v31, 0xdu, 0x1u); // 03854
        if (ex) v32 = asuint(float(v32 & 255u)); // 0385c
        if (ex) v34 = asuint(rcp_(abs(asfloat(v37)))); // 03860
        if (ex) v22 = asuint(fmad(fneg(abs(asfloat(v25))), asfloat(v22), 1.0f)); // 03868
        m8 = ex && (asfloat(0x3d99999au) > abs(asfloat(v29))); // 03870
        if (ex) v29 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v35))); // 0387c
        if (ex) v37 = bfe_u32(v30, 0xdu, 0x1u); // 03884
        if (ex) v36 = asuint(float(v36 & 255u)); // 0388c
        m2 = ex && (asfloat(0x3d99999au) > abs(asfloat(v22))); // 03890
        if (ex) v22 = asuint(float(v31 & 255u)); // 0389c
        if (ex) v31 = asuint(fmad(fneg(abs(asfloat(v25))), asfloat(v33), 1.0f)); // 038a0
        if (ex) v33 = m8 ? 0x3f800000u : 0x0u; // 038a8
        if (ex) v25 = asuint(fmad(fneg(abs(asfloat(v25))), asfloat(v34), 1.0f)); // 038b0
        if (ex) v35 = m2 ? 0x3f800000u : 0x0u; // 038b8
        if (ex) v22 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v22))); // 038c0
        m2 = ex && (asfloat(0x3d99999au) > abs(asfloat(v31))); // 038c8
        if (ex) v29 = asuint(mul_legacy(asfloat(v29), asfloat(v29))); // 038d4
        if (ex) v30 = asuint(float(v30 & 255u)); // 038d8
        if (ex) v31 = asuint(fadd(asfloat(v33), asfloat(v35))); // 038dc
        if (ex) v32 = asuint(fadd(asfloat(v36), asfloat(v32))); // 038e0
        if (ex) v34 = m2 ? 0x3f800000u : 0x0u; // 038e4
        m2 = ex && (asfloat(0x3d99999au) > abs(asfloat(v25))); // 038ec
        if (ex) v36 = asuint(float(v37 & 255u)); // 038f8
        if (ex) v25 = asuint(float(v28 & 255u)); // 038fc
        if (ex) v28 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v30))); // 03900
        if (ex) v29 = asuint(mul_legacy(asfloat(v29), asfloat(v35))); // 03908
        if (ex) v22 = asuint(mul_legacy(asfloat(v22), asfloat(v22))); // 0390c
        if (ex) v30 = m2 ? 0x3f800000u : 0x0u; // 03910
        if (ex) v31 = asuint(fadd(asfloat(v31), asfloat(v34))); // 03918
        if (ex) v35 = v21 >> (0xdu & 31u); // 03920
        if (ex) v37 = asuint(float(v38 & 255u)); // 03924
        if (ex) v32 = asuint(fadd(asfloat(v32), asfloat(v36))); // 03928
        if (ex) v21 = asuint(float(v21 & 255u)); // 0392c
        if (ex) v25 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v25))); // 03930
        if (ex) v29 = asuint(fmad(asfloat(v22), asfloat(v33), asfloat(v29))); // 03938
        if (ex) v22 = asuint(fadd(asfloat(v31), asfloat(v30))); // 0393c
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v28))); // 03940
        if (ex) v31 = 0x1u & v35; // 03944
        if (ex) v32 = asuint(fadd(asfloat(v32), asfloat(v37))); // 03948
        if (ex) v21 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v21))); // 0394c
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v25))); // 03954
        if (ex) v29 = asuint(fmad(asfloat(v28), asfloat(v34), asfloat(v29))); // 03958
        if (ex) v33 = asuint(rcp_(asfloat(v22))); // 0395c
        vcc = ex && (0x1u == v31); // 03960
        m2 = ex && (0.0f < asfloat(v32)); // 03964
        if (ex) v21 = asuint(mul_legacy(asfloat(v21), asfloat(v21))); // 0396c
        if (ex) v29 = asuint(fmad(asfloat(v25), asfloat(v30), asfloat(v29))); // 03970
        vcc = vcc || m2; scc = vcc; // 03974
        m2 = ex && (0.0f == asfloat(v22)); // 03978
        if (ex) v21 = vcc ? 0x0u : v21; // 03980
        if (ex) v25 = asuint(mul_legacy(asfloat(v29), asfloat(v33))); // 03988
        if (ex) v21 = m2 ? v21 : v25; // 0398c
        if (ex) v22 = asuint(saturate(fadd(asfloat(v21), asfloat(v27)))); // 03994
        if (ex) v27 = vcc ? v21 : v22; // 0399c
        j_039d8 = true; live = false; // 039a0
    }
    live = live || j_039a4; // 039a4
    if (live) {
        if (ex) v21 = v20; // 039a4
        j_039e8 = true; live = false; // 039a8
    }
    live = live || j_039ac; // 039ac
    if (live) {
        if (ex) { uint4 _t = tex_u(e_0_6e0).Load(int3(uint2(v22, v21), 0)); v21 = _t.x; } // 039b0
        if (ex) v21 = asuint(float(v21 & 255u)); // 039c0
        if (ex) v21 = asuint(mul_legacy(asfloat(0x3b808081u), asfloat(v21))); // 039c4
        if (ex) v27 = asuint(saturate(fmad(asfloat(v21), asfloat(v21), asfloat(v27)))); // 039cc
    }
    live = live || j_039d8; // 039d8
    if (live) {
        if (ex) v22 = asuint(mul_legacy(asfloat(v27), asfloat(v20))); // 039d8
        if (ex) v21 = asuint(mul_legacy(asfloat(v27), asfloat(v20))); // 039dc
        if (ex) v20 = v22; // 039e0
    }
    live = live || j_039e8; // 039e8
    if (live) {
        vcc = ex && (asfloat(0x38d1b717u) < asfloat(v20)); // 039e8
        m2 = ex && (asfloat(0x38d1b717u) < asfloat(v21)); // 039f0
        m2 = vcc || m2; scc = m2; // 039fc
        { bool _t = m2; m30 = ex; ex = ex && _t; scc = ex; } // 03a00
        j_055ec = j_055ec || (!ex); live = !(!ex); // 03a04
    }
    if (live) {
        if (ex) v21 = v8 >> (0x3u & 31u); // 03a18
        if (ex) v22 = 0x3u & v8; // 03a1c
        if (ex) v25 = asuint(saturate(vmad(asfloat(v26), -2.0f, 1.0f))); // 03a20
        if (ex) v26 = asuint(mul_legacy(asfloat(v6), asfloat(v2))); // 03a28
        if (ex) v21 = 0x1u & v21; // 03a2c
        vcc = ex && (0x1u == v22); // 03a30
        m2 = ex && (0.0f == asfloat(v25)); // 03a34
        if (ex) v22 = asuint(mul_legacy(asfloat(v5), asfloat(v2))); // 03a3c
        { uint4 _q0 = cb128_rows[s128 + 6u]; s16 = _q0.x; s17 = _q0.y; s18 = _q0.z; s19 = _q0.w; } // 03a44 (dcb128)
        { s20 = cb128_rows[s128 + 18u][2]; } // 03a4c (dcb128)
        { uint2 _w = raw_const(e_1_0, sh_1_0, 272u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint4 _q0 = _b.Load4(_o + 0u); s12 = _q0.x; s13 = _q0.y; s14 = _q0.z; s15 = _q0.w; } // 03a54
        m8 = ex && (0x1u == v21); // 03a60
        if (ex) v21 = asuint(mul_legacy(asfloat(v7), asfloat(v2))); // 03a68
        m10 = vcc || m8; scc = m10; // 03a6c
        vcc = m10 && m2; scc = vcc; // 03a70
        if (ex) v11 = asuint(fmad(asfloat(s19), asfloat(v26), asfloat(v11))); // 03a78
        if (ex) v9 = asuint(fmad(asfloat(s19), asfloat(v21), asfloat(v9))); // 03a7c
        if (ex) v10 = asuint(fmad(asfloat(s19), asfloat(v22), asfloat(v10))); // 03a80
        scc = (s20 != 0x0u); // 03a84
        m32 = scc ? ex : false; // 03a88
        { bool _t = vcc; m10 = ex; ex = ex && _t; scc = ex; } // 03a8c
        j_03ab0 = j_03ab0 || (!ex); live = !(!ex); // 03a90
    }
    if (live) {
        { s15 = cb128_rows[s128 + 11u][2]; } // 03aa0 (dcb128)
        if (ex) v21 = s15; // 03aac
    }
    live = live || j_03ab0; // 03ab0
    if (live) {
        ex = m10 && (!ex); scc = ex; // 03ab0
        j_03ad8 = j_03ad8 || (!ex); live = !(!ex); // 03ab4
    }
    if (live) {
        { s15 = cb128_rows[s128 + 7u][1]; } // 03ac4 (dcb128)
        if (ex) v21 = asuint(fmad(asfloat(s15), asfloat(v25), asfloat(s17))); // 03ad0
    }
    live = live || j_03ad8; // 03ad8
    if (live) {
        ex = m10; // 03ad8
        if (ex) v26 = s16; // 03adc
        if (ex) v27 = s18; // 03ae0
        { bool _t = vcc; m10 = ex; ex = ex && _t; scc = ex; } // 03ae4
        j_03b08 = j_03b08 || (!ex); live = !(!ex); // 03ae8
    }
    if (live) {
        { s15 = cb128_rows[s128 + 9u][2]; } // 03af8 (dcb128)
        if (ex) v27 = s15; // 03b04
    }
    live = live || j_03b08; // 03b08
    if (live) {
        ex = m10 && (!ex); scc = ex; // 03b08
        j_03b2c = j_03b2c || (!ex); live = !(!ex); // 03b0c
    }
    if (live) {
        { s15 = cb128_rows[s128 + 7u][2]; } // 03b1c (dcb128)
        if (ex) v27 = asuint(fmad(asfloat(s15), asfloat(v25), asfloat(v27))); // 03b28
    }
    live = live || j_03b2c; // 03b2c
    if (live) {
        ex = m10; // 03b2c
        { uint4 _q0 = cb128_rows[s128 + 15u]; s16 = _q0.x; s17 = _q0.y; s18 = _q0.z; s19 = _q0.w; } // 03b3c (dcb128)
        { bool _t = vcc; m10 = ex; ex = ex && _t; scc = ex; } // 03b44
        j_03b54 = j_03b54 || (!ex); live = !(!ex); // 03b48
    }
    if (live) {
        if (ex) v22 = s18; // 03b50
    }
    live = live || j_03b54; // 03b54
    if (live) {
        ex = m10 && (!ex); scc = ex; // 03b54
        j_03b68 = j_03b68 || (!ex); live = !(!ex); // 03b58
    }
    if (live) {
        if (ex) v22 = asuint(fmad(asfloat(s17), asfloat(v25), asfloat(s16))); // 03b60
    }
    live = live || j_03b68; // 03b68
    if (live) {
        ex = m10; // 03b68
        { bool _t = vcc; m10 = ex; ex = ex && _t; scc = ex; } // 03b6c
        j_03b94 = j_03b94 || (!ex); live = !(!ex); // 03b70
    }
    if (live) {
        { s15 = cb128_rows[s128 + 11u][1]; } // 03b84 (dcb128)
        if (ex) v28 = s15; // 03b90
    }
    live = live || j_03b94; // 03b94
    if (live) {
        ex = m10 && (!ex); scc = ex; // 03b94
        j_03bc0 = j_03bc0 || (!ex); live = !(!ex); // 03b98
    }
    if (live) {
        { s15 = cb128_rows[s128 + 7u][0]; } // 03bac (dcb128)
        if (ex) v28 = asuint(fmad(asfloat(s15), asfloat(v25), asfloat(v26))); // 03bb8
    }
    live = live || j_03bc0; // 03bc0
    if (live) {
        ex = m10; // 03bc0
        m10 = (m2 != true); scc = m10; // 03bc4
        { bool _t = m10; m10 = ex; ex = ex && _t; scc = ex; } // 03bc8
        j_03c30 = j_03c30 || (!ex); live = !(!ex); // 03bcc
    }
    if (live) {
        { uint4 _q0 = cb128_rows[s128 + 16u]; s16 = _q0.x; s17 = _q0.y; s18 = _q0.z; s19 = _q0.w; } // 03bdc (dcb128)
        { s15 = cb128_rows[s128 + 17u][0]; } // 03be4 (dcb128)
        if (ex) v26 = asuint(fsub(asfloat(s17), asfloat(s16))); // 03bf0
        if (ex) v29 = asuint(fsub(asfloat(v2), asfloat(s16))); // 03bf8
        if (ex) v26 = asuint(rcp_(asfloat(v26))); // 03bfc
        if (ex) v26 = asuint(saturate(mul_legacy(asfloat(v29), asfloat(v26)))); // 03c00
        if (ex) v29 = asuint(vmad(-2.0f, asfloat(v26), asfloat(0x40400000u))); // 03c08
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v26))); // 03c10
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v29))); // 03c14
        if (ex) v29 = asuint(fsub(asfloat(s18), asfloat(v22))); // 03c18
        if (ex) v22 = asuint(fmad(asfloat(v26), asfloat(v29), asfloat(v22))); // 03c1c
        if (ex) v29 = asuint(fsub(asfloat(s19), asfloat(v28))); // 03c20
        if (ex) v28 = asuint(fmad(asfloat(v29), asfloat(v26), asfloat(v28))); // 03c24
        if (ex) v29 = asuint(fsub(asfloat(s15), asfloat(v27))); // 03c28
        if (ex) v27 = asuint(fmad(asfloat(v29), asfloat(v26), asfloat(v27))); // 03c2c
    }
    live = live || j_03c30; // 03c30
    if (live) {
        ex = m10; // 03c30
        if (ex) v26 = 0x3f666666u; // 03c34
        m8 = (m8 != true); scc = m8; // 03c3c
        { bool _t = m8; m16 = ex; ex = ex && _t; scc = ex; } // 03c44
        j_03c68 = j_03c68 || (!ex); live = !(!ex); // 03c48
    }
    if (live) {
        { s8 = cb128_rows[s128 + 17u][1]; } // 03c58 (dcb128)
        if (ex) v26 = s8; // 03c64
    }
    live = live || j_03c68; // 03c68
    if (live) {
        ex = m16; // 03c68
        if (ex) v8 = v8 >> (0x6u & 31u); // 03c6c
        if (ex) v8 = 0x1u & v8; // 03c70
        m8 = ex && (0x1u == v8); // 03c74
        m8 = m8 || vcc; scc = m8; // 03c7c
        { bool _t = m8; m16 = ex; ex = ex && _t; scc = ex; } // 03c80
        j_03cc4 = j_03cc4 || (!ex); live = !(!ex); // 03c84
    }
    if (live) {
        if (ex) v8 = asuint(mul_legacy(asfloat(v16), asfloat(v7))); // 03c88
        s8 = 0x3ba3d70au; // 03c8c
        if (ex) v29 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v24), asfloat(s8))); // 03c94
        if (ex) v8 = asuint(fmad(asfloat(v19), asfloat(v6), asfloat(v8))); // 03ca0
        if (ex) v8 = asuint(fmad(asfloat(v17), asfloat(v5), asfloat(v8))); // 03ca4
        if (ex) v8 = asuint(mul_legacy(asfloat(v8), asfloat(v8))); // 03ca8
        if (ex) v8 = asuint(saturate(fmad(fneg(asfloat(v8)), asfloat(v8), 1.0f))); // 03cac
        if (ex) v8 = asuint(mul_legacy(asfloat(v8), asfloat(v29))); // 03cb4
        if (ex) v11 = asuint(fmad(asfloat(v8), asfloat(v19), asfloat(v11))); // 03cb8
        if (ex) v9 = asuint(fmad(asfloat(v8), asfloat(v16), asfloat(v9))); // 03cbc
        if (ex) v10 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v10))); // 03cc0
    }
    live = live || j_03cc4; // 03cc4
    if (live) {
        ex = m16 && (!ex); scc = ex; // 03cc4
        j_03d2c = j_03d2c || (!ex); live = !(!ex); // 03cc8
    }
    if (live) {
        if (ex) v8 = 0xc20u & v12; // 03ccc
        m10 = ex && (0x5u != v23); // 03cd4
        m8 = ex && (0x0u == v8); // 03cdc
        m0 = m0 && m8; scc = m0; // 03ce4
        m0 = m0 && m10; scc = m0; // 03ce8
        { bool _t = m0; m0 = ex; ex = ex && _t; scc = ex; } // 03cec
        if (ex) v8 = asuint(mul_legacy(asfloat(v16), asfloat(v7))); // 03cf0
        s8 = 0x3ba3d70au; // 03cf4
        if (ex) v12 = asuint(fmad(asfloat(0x3ba3d70au), asfloat(v24), asfloat(s8))); // 03cfc
        if (ex) v8 = asuint(fmad(asfloat(v19), asfloat(v6), asfloat(v8))); // 03d08
        if (ex) v8 = asuint(fmad(asfloat(v17), asfloat(v5), asfloat(v8))); // 03d0c
        if (ex) v8 = asuint(mul_legacy(asfloat(v8), asfloat(v8))); // 03d10
        if (ex) v8 = asuint(saturate(fmad(fneg(asfloat(v8)), asfloat(v8), 1.0f))); // 03d14
        if (ex) v8 = asuint(mul_legacy(asfloat(v8), asfloat(v12))); // 03d1c
        if (ex) v11 = asuint(fmad(asfloat(v8), asfloat(v19), asfloat(v11))); // 03d20
        if (ex) v9 = asuint(fmad(asfloat(v8), asfloat(v16), asfloat(v9))); // 03d24
        if (ex) v10 = asuint(fmad(asfloat(v8), asfloat(v17), asfloat(v10))); // 03d28
    }
    live = live || j_03d2c; // 03d2c
    if (live) {
        ex = m16; // 03d2c
        if (ex) v8 = 0x3ecccccdu; // 03d38
        if (ex) v8 = vcc ? v8 : 0x40200000u; // 03d40
        if (ex) v19 = asuint(vmax(asfloat(v2), asfloat(v8))); // 03d48
        if (ex) v8 = asuint(sqrt_(asfloat(v27))); // 03d4c
        if (ex) v19 = asuint(mul_legacy(asfloat(v19), asfloat(v28))); // 03d50
        { s8 = cb128_rows[s128 + 15u][3]; } // 03d58 (dcb128)
        { bool _t = m2; m2 = ex; ex = ex && _t; scc = ex; } // 03d60
        j_03d84 = j_03d84 || (!ex); live = !(!ex); // 03d64
    }
    if (live) {
        if (ex) v16 = 0x3e4ccccdu; // 03d68
        if (ex) v16 = vcc ? v16 : 0x41000000u; // 03d70
        if (ex) v17 = asuint(vmin(asfloat(v16), asfloat(v19))); // 03d78
        if (ex) v16 = s8; // 03d80
    }
    live = live || j_03d84; // 03d84
    if (live) {
        ex = m2 && (!ex); scc = ex; // 03d84
        j_03dc8 = j_03dc8 || (!ex); live = !(!ex); // 03d88
    }
    if (live) {
        if (ex) v16 = asuint(fmad(asfloat(0x3f266666u), asfloat(v25), 1.0f)); // 03d8c
        s0 = s8 & 0xffffffefu; scc = (s0 != 0u); // 03d9c
        if (ex) v17 = s0; // 03da4
        m0 = ex && (asfloat(v25) > asfloat(v24)); // 03da8
        if (ex) v12 = asuint(fmad(asfloat(v19), asfloat(v16), asfloat(0xc1000000u))); // 03db0
        if (ex) v16 = m0 ? v17 : s8; // 03db8
        if (ex) v17 = asuint(fmad(asfloat(v12), asfloat(v25), asfloat(0x41000000u))); // 03dc0
    }
    live = live || j_03dc8; // 03dc8
    if (live) {
        ex = m2; // 03dc8
        if (ex) v19 = asuint(mul_legacy(asfloat(s13), asfloat(v7))); // 03dcc
        if (ex) v7 = asuint(mul_legacy(asfloat(s12), asfloat(v17))); // 03dd0
        if (ex) v12 = asuint(mul_legacy(asfloat(s13), asfloat(v17))); // 03dd4
        if (ex) v17 = asuint(mul_legacy(asfloat(s14), asfloat(v17))); // 03dd8
        m8 = (vcc != true); scc = m8; // 03de0
        if (ex) v19 = asuint(fmad(asfloat(s12), asfloat(v6), asfloat(v19))); // 03de4
        if (ex) v6 = 0xfffffffdu + v23; // 03de8
        if (ex) v19 = asuint(fmad(asfloat(s14), asfloat(v5), asfloat(v19))); // 03dec
        m0 = ex && (0x1u < v6); // 03df0
        if (ex) v6 = 0x3c4ccccdu; // 03df8
        m2 = ex && (-0.0f > asfloat(v19)); // 03e00
        m0 = m0 && m8; scc = m0; // 03e0c
        if (ex) v5 = m2 ? 0x3f800000u : 0x0u; // 03e10
        { bool _t = m0; m8 = ex; ex = ex && _t; scc = ex; } // 03e18
        j_03e3c = j_03e3c || (!ex); live = !(!ex); // 03e1c
    }
    if (live) {
        { s0 = cb128_rows[s128 + 9u][3]; } // 03e2c (dcb128)
        if (ex) v6 = s0; // 03e38
    }
    live = live || j_03e3c; // 03e3c
    if (live) {
        ex = m8; // 03e3c
        if (ex) v19 = 0x3f933333u; // 03e58
        if (ex) v25 = asuint(fsub(asfloat(v11), asfloat(v7))); // 03e60
        if (ex) v12 = asuint(fsub(asfloat(v9), asfloat(v12))); // 03e64
        if (ex) v30 = m32 ? 0x40000000u : 0x3f800000u; // 03e68
        if (ex) v17 = asuint(fsub(asfloat(v10), asfloat(v17))); // 03e70
        if (ex) v7 = vcc ? v19 : 0x3fa00000u; // 03e74
        if (ex) v23 = 0x40c00000u; // 03e7c
        if (ex) v29 = v16 >> (0x2u & 31u); // 03e84
        if (ex) v31 = v16 >> (0x9u & 31u); // 03e88
        if (ex) v23 = vcc ? v23 : 0x42000000u; // 03e8c
        if (ex) v31 = 0x1u & v31; // 03e94
        if (ex) v23 = asuint(rcp_(asfloat(v23))); // 03e98
        { uint4 _q0 = cb128_rows[s128 + 31u]; s8 = _q0.x; s9 = _q0.y; s10 = _q0.z; s11 = _q0.w; uint4 _q4 = cb128_rows[s128 + 32u]; s12 = _q4.x; s13 = _q4.y; s14 = _q4.z; s15 = _q4.w; uint4 _q8 = cb128_rows[s128 + 33u]; s16 = _q8.x; s17 = _q8.y; s18 = _q8.z; s19 = _q8.w; uint4 _q12 = cb128_rows[s128 + 34u]; s20 = _q12.x; s21 = _q12.y; s22 = _q12.z; s23 = _q12.w; } // 03ea0 (dcb128)
        { s36 = cb129_rows[s129 + 22u][2]; s37 = cb129_rows[s129 + 22u][3]; } // 03ea8 (dcb129)
        { s32 = cb129_rows[s129 + 23u][2]; s33 = cb129_rows[s129 + 23u][3]; } // 03eb0 (dcb129)
        { s34 = cb129_rows[s129 + 24u][2]; s35 = cb129_rows[s129 + 24u][3]; } // 03eb8 (dcb129)
        if (ex) v19 = asuint(mul_legacy(asfloat(s11), asfloat(v25))); // 03ec4
        if (ex) v27 = asuint(mul_legacy(asfloat(s9), asfloat(v25))); // 03ec8
        if (ex) v28 = asuint(mul_legacy(asfloat(s8), asfloat(v25))); // 03ecc
        { s8 = cb129_rows[s129 + 25u][2]; s9 = cb129_rows[s129 + 25u][3]; } // 03ed0 (dcb129)
        if (ex) v33 = asuint(mul_legacy(asfloat(s37), asfloat(v11))); // 03ed8
        if (ex) v19 = asuint(fmad(asfloat(s15), asfloat(v12), asfloat(v19))); // 03edc
        if (ex) v27 = asuint(fmad(asfloat(s13), asfloat(v12), asfloat(v27))); // 03ee0
        if (ex) v28 = asuint(fmad(asfloat(s12), asfloat(v12), asfloat(v28))); // 03ee4
        { uint2 _w = raw_const(e_1_80, sh_1_80, 68u); ByteAddressBuffer _b = heap_bab(_w.x); uint _o = _w.y << 2u; uint2 _q0 = _b.Load2(_o + 0u); s0 = _q0.x; s1 = _q0.y; } // 03ee8
        if (ex) v25 = asuint(mul_legacy(asfloat(s10), asfloat(v25))); // 03ef0
        if (ex) v19 = asuint(fmad(asfloat(s19), asfloat(v17), asfloat(v19))); // 03ef4
        if (ex) v27 = asuint(fmad(asfloat(s17), asfloat(v17), asfloat(v27))); // 03ef8
        if (ex) v28 = asuint(fmad(asfloat(s16), asfloat(v17), asfloat(v28))); // 03efc
        if (ex) v33 = asuint(fmad(asfloat(s33), asfloat(v9), asfloat(v33))); // 03f00
        if (ex) v11 = asuint(mul_legacy(asfloat(s36), asfloat(v11))); // 03f04
        if (ex) v19 = asuint(fadd(asfloat(s23), asfloat(v19))); // 03f08
        if (ex) v27 = asuint(fsub(fneg(asfloat(s21)), asfloat(v27))); // 03f0c
        if (ex) v28 = asuint(fadd(asfloat(s20), asfloat(v28))); // 03f14
        if (ex) v25 = asuint(fmad(asfloat(s14), asfloat(v12), asfloat(v25))); // 03f18
        if (ex) v33 = asuint(fmad(asfloat(s35), asfloat(v10), asfloat(v33))); // 03f1c
        if (ex) v32 = asuint(rcp_(asfloat(v19))); // 03f20
        if (ex) v34 = asuint(fmul(fadd(asfloat(v27), asfloat(v19)), 0.5f)); // 03f24
        if (ex) v19 = asuint(fmul(fadd(asfloat(v28), asfloat(v19)), 0.5f)); // 03f2c
        if (ex) v11 = asuint(fmad(asfloat(s32), asfloat(v9), asfloat(v11))); // 03f34
        if (ex) v25 = asuint(fmad(asfloat(s18), asfloat(v17), asfloat(v25))); // 03f38
        if (ex) v12 = asuint(fadd(asfloat(s9), asfloat(v33))); // 03f40
        if (ex) v11 = asuint(fmad(asfloat(s34), asfloat(v10), asfloat(v11))); // 03f44
        if (ex) v10 = asuint(fadd(asfloat(s22), asfloat(v25))); // 03f48
        if (ex) v27 = asuint(fmad(asfloat(v34), asfloat(v32), fneg(asfloat(v4)))); // 03f4c
        if (ex) v9 = asuint(fmad(asfloat(v19), asfloat(v32), fneg(asfloat(v3)))); // 03f54
        if (ex) v17 = asuint(rcp_(asfloat(v12))); // 03f5c
        if (ex) v12 = 0x1u & v29; // 03f60
        if (ex) v33 = asuint(fadd(asfloat(s8), asfloat(v11))); // 03f64
        if (ex) v28 = asuint(mul_legacy(asfloat(v27), asfloat(v23))); // 03f68
        if (ex) v27 = asuint(mul_legacy(asfloat(v9), asfloat(v23))); // 03f6c
        if (ex) v29 = asuint(mul_legacy(asfloat(v10), asfloat(v32))); // 03f70
        vcc = ex && (0x1u == v12); // 03f74
        if (ex) v11 = 0xffffffffu; // 03f78
        if (ex) v9 = asuint(mul_legacy(asfloat(s1), asfloat(v28))); // 03f7c
        if (ex) v25 = asuint(mul_legacy(asfloat(s0), asfloat(v27))); // 03f80
        if (ex) v12 = asuint(fmad(asfloat(v17), fneg(asfloat(v33)), asfloat(v29))); // 03f84
        if (ex) v10 = vcc ? v22 : v21; // 03f8c
        m0 = ex; // 03f90
        if (ex) v9 = asuint(mul_legacy(asfloat(v9), asfloat(v9))); // 03f94
        if (ex) v22 = asuint(mul_legacy(asfloat(v12), asfloat(v23))); // 03f98
        if (ex) v12 = vcc ? v26 : v8; // 03f9c
        if (ex) v26 = asuint(mul_legacy(asfloat(v27), asfloat(v30))); // 03fa0
        if (ex) v9 = asuint(fmad(asfloat(v25), asfloat(v25), asfloat(v9))); // 03fa4
        if (ex) v25 = asuint(mul_legacy(asfloat(v33), asfloat(v17))); // 03fa8
        if (ex) v33 = asuint(mul_legacy(asfloat(v28), asfloat(v30))); // 03fac
        if (ex) v30 = asuint(mul_legacy(asfloat(v22), asfloat(v30))); // 03fb0
        if (ex) v17 = asuint(mul_legacy(asfloat(v19), asfloat(v32))); // 03fb4
        if (ex) v9 = asuint(rsq_(asfloat(v9))); // 03fb8
        if (ex) v19 = asuint(mul_legacy(asfloat(v34), asfloat(v32))); // 03fbc
        if (ex) v3 = asuint(fmad(asfloat(v26), asfloat(v9), asfloat(v3))); // 03fc0
        if (ex) v4 = asuint(fmad(asfloat(v33), asfloat(v9), asfloat(v4))); // 03fc4
        if (ex) v25 = asuint(fmad(asfloat(v30), asfloat(v9), asfloat(v25))); // 03fc8
        if (ex) v9 = 0x3f800000u; // 03fcc
        ex = ex && (0x1u == v31); // 03fd0
        if (ex) v9 = asuint(fsub(asfloat(v29), asfloat(v25))); // 03fd4
        if (ex) v11 = asuint(fsub(asfloat(v25), asfloat(v9))); // 03fd8
        if (ex) v9 = asuint(vmax(abs(asfloat(v9)), asfloat(v11))); // 03fdc
        if (ex) v11 = 0x0u; // 03fe4
        ex = m0; // 03fe8
        if (ex) v29 = asuint(fmad(asfloat(v27), asfloat(v24), asfloat(v3))); // 03ff4
        if (ex) v30 = asuint(fmad(asfloat(v28), asfloat(v24), asfloat(v4))); // 03ffc
        if (ex) v31 = 0x20u & v16; // 04004
        if (ex) v26 = asuint(fmad(asfloat(v22), asfloat(v24), asfloat(v25))); // 04008
        m24 = ex; // 04010
        { s0 = cb132_rows[s132 + 33u][2]; } // 04018 (dcb132)
        s1 = 0xc00000u; // 04020
        s2 = 0x14000000u; // 04028
        s3 = 0x0u; // 0402c
        s0 = s0 << (0x5u & 31u); scc = (s0 != 0u); // 04034
        heap0_slot = min(s0 >> 5u, TITLE_SLOTS_END); // 04038
        s0 = 0x1b6u; // 04040
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v29), asfloat(v30)), 0.0f); v29 = asuint(_t.x); } // 04048
        vcc = ex && (0.0f > asfloat(v29)); // 04058
        if (ex) v30 = 0x7fffffffu & v29; // 0405c
        if (ex) v29 = vcc ? v8 : v12; // 04064
        ex = ex && (0x0u == v31); // 04068
        j_04b78 = j_04b78 || (!ex); live = !(!ex); // 0406c
    }
    if (live) {
        m2 = ex; // 04070
        ex = ex && (0xffffffffu == v11); // 04074
        j_040bc = j_040bc || (!ex); live = !(!ex); // 04078
    }
    if (live) {
        if (ex) v17 = asuint(fadd(asfloat(s59), 1.0f)); // 0407c
        if (ex) v19 = vcc ? v10 : v21; // 04084
        m16 = ex; // 04088
        if (ex) v31 = asuint(fsub(asfloat(v17), asfloat(v30))); // 0408c
        if (ex) v32 = asuint(fsub(asfloat(v17), asfloat(v26))); // 04090
        if (ex) v17 = 0x3f800000u; // 04094
        if (ex) v19 = asuint(mul_legacy(asfloat(v19), asfloat(v31))); // 04098
        ex = ex && (asfloat(v32) < asfloat(v19)); // 0409c
        m0 = ex && (asfloat(v30) < asfloat(v26)); // 040a0
        if (ex) v19 = m0 ? 0x0u : 0xbf800000u; // 040a8
        if (ex) v17 = asuint(fmad(asfloat(v19), asfloat(v29), 1.0f)); // 040b0
        ex = m16; // 040b8
    }
    live = live || j_040bc; // 040bc
    if (live) {
        ex = m2 && (!ex); scc = ex; // 040bc
        if (ex) v26 = asuint(fmad(asfloat(v9), asfloat(v23), asfloat(v26))); // 040c0
        if (ex) v17 = asuint(mul_legacy(asfloat(v9), asfloat(v23))); // 040c4
        if (ex) v19 = asuint(fsub(asfloat(v26), asfloat(v30))); // 040c8
        if (ex) v26 = asuint(fsub(1.0f, asfloat(v29))); // 040cc
        m0 = ex && (abs(asfloat(v19)) < asfloat(v17)); // 040d0
        if (ex) v17 = m0 ? v26 : 0x3f800000u; // 040d8
        ex = m2; // 040e0
        if (ex) v26 = asuint(fadd(asfloat(v4), asfloat(v28))); // 040e4
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v7))); // 040e8
        if (ex) v19 = asuint(fadd(asfloat(v3), asfloat(v27))); // 040ec
        if (ex) v29 = asuint(mul_legacy(asfloat(v27), asfloat(v7))); // 040f0
        s0 = 0x1b6u; // 040f4
        s1 = 0xc00000u; // 040f8
        if (ex) v4 = asuint(fmad(asfloat(v28), asfloat(v24), asfloat(v26))); // 04100
        s2 = 0x14000000u; // 04108
        if (ex) v3 = asuint(fmad(asfloat(v29), asfloat(v24), asfloat(v19))); // 0410c
        s3 = 0x0u; // 04114
        if (ex) v27 = asuint(fadd(asfloat(v25), asfloat(v22))); // 04118
        if (ex) v30 = asuint(mul_legacy(asfloat(v22), asfloat(v7))); // 0411c
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v3), asfloat(v4)), 0.0f); v4 = asuint(_t.x); } // 04120
        if (ex) v3 = asuint(mul_legacy(asfloat(v23), asfloat(v7))); // 04128
        m2 = ex; // 0412c
        if (ex) v22 = asuint(fmad(asfloat(v30), asfloat(v24), asfloat(v27))); // 04130
        m0 = ex && (0.0f > asfloat(v4)); // 0413c
        if (ex) v23 = 0x7fffffffu & v4; // 04144
        if (ex) v4 = m0 ? v8 : v12; // 0414c
        ex = ex && (0xffffffffu == v11); // 04154
        j_041a0 = j_041a0 || (!ex); live = !(!ex); // 04158
    }
    if (live) {
        if (ex) v25 = asuint(fadd(asfloat(s59), 1.0f)); // 0415c
        if (ex) v31 = m0 ? v10 : v21; // 04164
        m16 = ex; // 0416c
        if (ex) v32 = asuint(fsub(asfloat(v25), asfloat(v23))); // 04170
        if (ex) v25 = asuint(fsub(asfloat(v25), asfloat(v22))); // 04174
        if (ex) v32 = asuint(mul_legacy(asfloat(v31), asfloat(v32))); // 04178
        if (ex) v31 = 0x3f800000u; // 0417c
        ex = ex && (asfloat(v25) < asfloat(v32)); // 04180
        m0 = ex && (asfloat(v23) < asfloat(v22)); // 04184
        if (ex) v22 = m0 ? 0x0u : 0xbf800000u; // 0418c
        if (ex) v31 = asuint(fmad(asfloat(v22), asfloat(v4), 1.0f)); // 04194
        ex = m16; // 0419c
    }
    live = live || j_041a0; // 041a0
    if (live) {
        ex = m2 && (!ex); scc = ex; // 041a0
        if (ex) v22 = asuint(fmad(asfloat(v9), asfloat(v3), asfloat(v22))); // 041a4
        if (ex) v25 = asuint(mul_legacy(asfloat(v9), asfloat(v3))); // 041a8
        if (ex) v4 = asuint(fsub(1.0f, asfloat(v4))); // 041ac
        if (ex) v22 = asuint(fsub(asfloat(v22), asfloat(v23))); // 041b0
        m0 = ex && (abs(asfloat(v22)) < asfloat(v25)); // 041b4
        if (ex) v31 = m0 ? v4 : 0x3f800000u; // 041bc
        ex = m2; // 041c4
        if (ex) v22 = asuint(fadd(asfloat(v26), asfloat(v28))); // 041c8
        if (ex) v26 = asuint(mul_legacy(asfloat(v28), asfloat(v7))); // 041cc
        if (ex) v4 = asuint(fadd(asfloat(v19), asfloat(v29))); // 041d0
        if (ex) v25 = asuint(mul_legacy(asfloat(v29), asfloat(v7))); // 041d4
        s0 = 0x1b6u; // 041d8
        s1 = 0xc00000u; // 041dc
        if (ex) v23 = asuint(fmad(asfloat(v26), asfloat(v24), asfloat(v22))); // 041e4
        s2 = 0x14000000u; // 041ec
        if (ex) v19 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v4))); // 041f0
        s3 = 0x0u; // 041f8
        if (ex) v28 = asuint(mul_legacy(asfloat(v3), asfloat(v7))); // 041fc
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v19), asfloat(v23)), 0.0f); v29 = asuint(_t.x); } // 04200
        if (ex) v23 = asuint(fadd(asfloat(v27), asfloat(v30))); // 0420c
        if (ex) v27 = asuint(mul_legacy(asfloat(v30), asfloat(v7))); // 04210
        if (ex) v19 = asuint(mul_legacy(asfloat(v31), asfloat(v17))); // 04214
        m2 = ex; // 04218
        if (ex) v17 = asuint(fmad(asfloat(v27), asfloat(v24), asfloat(v23))); // 0421c
        m0 = ex && (0.0f > asfloat(v29)); // 04228
        if (ex) v29 = 0x7fffffffu & v29; // 04230
        if (ex) v3 = m0 ? v8 : v12; // 04238
        ex = ex && (0xffffffffu == v11); // 04240
        j_0428c = j_0428c || (!ex); live = !(!ex); // 04244
    }
    if (live) {
        if (ex) v30 = asuint(fadd(asfloat(s59), 1.0f)); // 04248
        if (ex) v31 = m0 ? v10 : v21; // 04250
        m16 = ex; // 04258
        if (ex) v32 = asuint(fsub(asfloat(v30), asfloat(v29))); // 0425c
        if (ex) v30 = asuint(fsub(asfloat(v30), asfloat(v17))); // 04260
        if (ex) v32 = asuint(mul_legacy(asfloat(v31), asfloat(v32))); // 04264
        if (ex) v31 = 0x3f800000u; // 04268
        ex = ex && (asfloat(v30) < asfloat(v32)); // 0426c
        m0 = ex && (asfloat(v29) < asfloat(v17)); // 04270
        if (ex) v17 = m0 ? 0x0u : 0xbf800000u; // 04278
        if (ex) v31 = asuint(fmad(asfloat(v17), asfloat(v3), 1.0f)); // 04280
        ex = m16; // 04288
    }
    live = live || j_0428c; // 0428c
    if (live) {
        ex = m2 && (!ex); scc = ex; // 0428c
        if (ex) v17 = asuint(fmad(asfloat(v9), asfloat(v28), asfloat(v17))); // 04290
        if (ex) v30 = asuint(mul_legacy(asfloat(v9), asfloat(v28))); // 04294
        if (ex) v3 = asuint(fsub(1.0f, asfloat(v3))); // 04298
        if (ex) v17 = asuint(fsub(asfloat(v17), asfloat(v29))); // 0429c
        m0 = ex && (abs(asfloat(v17)) < asfloat(v30)); // 042a0
        if (ex) v31 = m0 ? v3 : 0x3f800000u; // 042a8
        ex = m2; // 042b0
        if (ex) v29 = asuint(fadd(asfloat(v4), asfloat(v25))); // 042b4
        if (ex) v30 = asuint(fadd(asfloat(v22), asfloat(v26))); // 042b8
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v7))); // 042bc
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v7))); // 042c0
        s0 = 0x1b6u; // 042c4
        s1 = 0xc00000u; // 042c8
        s2 = 0x14000000u; // 042d0
        if (ex) v3 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v29))); // 042d4
        if (ex) v4 = asuint(fmad(asfloat(v26), asfloat(v24), asfloat(v30))); // 042dc
        s3 = 0x0u; // 042e4
        if (ex) v17 = asuint(mul_legacy(asfloat(v27), asfloat(v7))); // 042e8
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v3), asfloat(v4)), 0.0f); v22 = asuint(_t.x); } // 042ec
        if (ex) v4 = asuint(fadd(asfloat(v23), asfloat(v27))); // 042f4
        if (ex) v3 = asuint(mul_legacy(asfloat(v19), asfloat(v31))); // 042f8
        if (ex) v19 = asuint(mul_legacy(asfloat(v28), asfloat(v7))); // 042fc
        m2 = ex; // 04300
        if (ex) v23 = asuint(fmad(asfloat(v17), asfloat(v24), asfloat(v4))); // 04304
        m0 = ex && (0.0f > asfloat(v22)); // 04310
        if (ex) v28 = 0x7fffffffu & v22; // 04318
        if (ex) v22 = m0 ? v8 : v12; // 04320
        ex = ex && (0xffffffffu == v11); // 04328
        j_04374 = j_04374 || (!ex); live = !(!ex); // 0432c
    }
    if (live) {
        if (ex) v27 = asuint(fadd(asfloat(s59), 1.0f)); // 04330
        if (ex) v31 = m0 ? v10 : v21; // 04338
        m16 = ex; // 04340
        if (ex) v32 = asuint(fsub(asfloat(v27), asfloat(v28))); // 04344
        if (ex) v33 = asuint(fsub(asfloat(v27), asfloat(v23))); // 04348
        if (ex) v27 = 0x3f800000u; // 0434c
        if (ex) v31 = asuint(mul_legacy(asfloat(v31), asfloat(v32))); // 04350
        ex = ex && (asfloat(v33) < asfloat(v31)); // 04354
        m0 = ex && (asfloat(v28) < asfloat(v23)); // 04358
        if (ex) v23 = m0 ? 0x0u : 0xbf800000u; // 04360
        if (ex) v27 = asuint(fmad(asfloat(v23), asfloat(v22), 1.0f)); // 04368
        ex = m16; // 04370
    }
    live = live || j_04374; // 04374
    if (live) {
        ex = m2 && (!ex); scc = ex; // 04374
        if (ex) v23 = asuint(fmad(asfloat(v9), asfloat(v19), asfloat(v23))); // 04378
        if (ex) v27 = asuint(mul_legacy(asfloat(v9), asfloat(v19))); // 0437c
        if (ex) v22 = asuint(fsub(1.0f, asfloat(v22))); // 04380
        if (ex) v23 = asuint(fsub(asfloat(v23), asfloat(v28))); // 04384
        m0 = ex && (abs(asfloat(v23)) < asfloat(v27)); // 04388
        if (ex) v27 = m0 ? v22 : 0x3f800000u; // 04390
        ex = m2; // 04398
        if (ex) v22 = asuint(fadd(asfloat(v29), asfloat(v25))); // 0439c
        if (ex) v23 = asuint(fadd(asfloat(v30), asfloat(v26))); // 043a0
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v7))); // 043a4
        if (ex) v26 = asuint(mul_legacy(asfloat(v26), asfloat(v7))); // 043a8
        s0 = 0x1b6u; // 043ac
        s1 = 0xc00000u; // 043b0
        s2 = 0x14000000u; // 043b8
        if (ex) v28 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v22))); // 043bc
        if (ex) v29 = asuint(fmad(asfloat(v26), asfloat(v24), asfloat(v23))); // 043c4
        s3 = 0x0u; // 043cc
        if (ex) v16 = 0x10u & v16; // 043d0
        if (ex) v4 = asuint(fadd(asfloat(v4), asfloat(v17))); // 043d4
        if (ex) v3 = asuint(mul_legacy(asfloat(v3), asfloat(v27))); // 043d8
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v28), asfloat(v29)), 0.0f); v28 = asuint(_t.x); } // 043dc
        m0 = ex && (0x0u == v16); // 043e8
        if (ex) v16 = asuint(mul_legacy(asfloat(v17), asfloat(v7))); // 043f0
        if (ex) v17 = asuint(mul_legacy(asfloat(v19), asfloat(v7))); // 043f4
        if (ex) v19 = asuint(fmad(asfloat(v16), asfloat(v24), asfloat(v4))); // 043f8
        m2 = ex && (0.0f > asfloat(v28)); // 04404
        m16 = m0 || m2; scc = m16; // 0440c
        if (ex) v29 = m16 ? 0x3f800000u : 0x0u; // 04410
        m16 = ex; // 04418
        if (ex) v30 = asuint(mul_legacy(asfloat(v29), asfloat(v12))); // 0441c
        if (ex) v29 = 0x7fffffffu & v28; // 04420
        if (ex) v28 = m2 ? v8 : v30; // 04428
        ex = ex && (0xffffffffu == v11); // 04430
        j_0447c = j_0447c || (!ex); live = !(!ex); // 04434
    }
    if (live) {
        if (ex) v27 = asuint(fadd(asfloat(s59), 1.0f)); // 04438
        if (ex) v30 = m2 ? v10 : v21; // 04440
        m18 = ex; // 04448
        if (ex) v31 = asuint(fsub(asfloat(v27), asfloat(v29))); // 0444c
        if (ex) v32 = asuint(fsub(asfloat(v27), asfloat(v19))); // 04450
        if (ex) v27 = 0x3f800000u; // 04454
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 04458
        ex = ex && (asfloat(v32) < asfloat(v30)); // 0445c
        m2 = ex && (asfloat(v29) < asfloat(v19)); // 04460
        if (ex) v19 = m2 ? 0x0u : 0xbf800000u; // 04468
        if (ex) v27 = asuint(fmad(asfloat(v28), asfloat(v19), 1.0f)); // 04470
        ex = m18; // 04478
    }
    live = live || j_0447c; // 0447c
    if (live) {
        ex = m16 && (!ex); scc = ex; // 0447c
        if (ex) v19 = asuint(fmad(asfloat(v9), asfloat(v17), asfloat(v19))); // 04480
        if (ex) v27 = asuint(mul_legacy(asfloat(v9), asfloat(v17))); // 04484
        if (ex) v28 = asuint(fsub(1.0f, asfloat(v28))); // 04488
        if (ex) v19 = asuint(fsub(asfloat(v19), asfloat(v29))); // 0448c
        m2 = ex && (abs(asfloat(v19)) < asfloat(v27)); // 04490
        if (ex) v27 = m2 ? v28 : 0x3f800000u; // 04498
        ex = m16; // 044a0
        if (ex) v19 = asuint(fadd(asfloat(v22), asfloat(v25))); // 044a4
        if (ex) v22 = asuint(fadd(asfloat(v23), asfloat(v26))); // 044a8
        if (ex) v23 = asuint(mul_legacy(asfloat(v25), asfloat(v7))); // 044ac
        if (ex) v25 = asuint(mul_legacy(asfloat(v26), asfloat(v7))); // 044b0
        s16 = 0x1b6u; // 044b4
        s17 = 0xc00000u; // 044b8
        s18 = 0x14000000u; // 044c0
        if (ex) v26 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v19))); // 044c4
        if (ex) v28 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v22))); // 044cc
        s19 = 0x0u; // 044d4
        if (ex) v4 = asuint(fadd(asfloat(v4), asfloat(v16))); // 044d8
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v7))); // 044dc
        if (ex) v3 = asuint(mul_legacy(asfloat(v3), asfloat(v27))); // 044e0
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v28)), 0.0f); v26 = asuint(_t.x); } // 044e4
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v7))); // 044f0
        if (ex) v27 = asuint(fmad(asfloat(v16), asfloat(v24), asfloat(v4))); // 044f4
        m2 = ex && (0.0f > asfloat(v26)); // 04500
        if (ex) v29 = 0x7fffffffu & v26; // 04508
        m16 = m0 || m2; scc = m16; // 04510
        if (ex) v28 = m16 ? 0x3f800000u : 0x0u; // 04514
        m16 = ex; // 0451c
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v12))); // 04520
        if (ex) v28 = m2 ? v8 : v28; // 04524
        ex = ex && (0xffffffffu == v11); // 0452c
        j_04578 = j_04578 || (!ex); live = !(!ex); // 04530
    }
    if (live) {
        if (ex) v26 = asuint(fadd(asfloat(s59), 1.0f)); // 04534
        if (ex) v30 = m2 ? v10 : v21; // 0453c
        m18 = ex; // 04544
        if (ex) v31 = asuint(fsub(asfloat(v26), asfloat(v29))); // 04548
        if (ex) v32 = asuint(fsub(asfloat(v26), asfloat(v27))); // 0454c
        if (ex) v26 = 0x3f800000u; // 04550
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 04554
        ex = ex && (asfloat(v32) < asfloat(v30)); // 04558
        m2 = ex && (asfloat(v29) < asfloat(v27)); // 0455c
        if (ex) v26 = m2 ? 0x0u : 0xbf800000u; // 04564
        if (ex) v26 = asuint(fmad(asfloat(v28), asfloat(v26), 1.0f)); // 0456c
        ex = m18; // 04574
    }
    live = live || j_04578; // 04578
    if (live) {
        ex = m16 && (!ex); scc = ex; // 04578
        if (ex) v27 = asuint(fmad(asfloat(v9), asfloat(v17), asfloat(v27))); // 0457c
        if (ex) v26 = asuint(mul_legacy(asfloat(v9), asfloat(v17))); // 04580
        if (ex) v28 = asuint(fsub(1.0f, asfloat(v28))); // 04584
        if (ex) v27 = asuint(fsub(asfloat(v27), asfloat(v29))); // 04588
        m2 = ex && (abs(asfloat(v27)) < asfloat(v26)); // 0458c
        if (ex) v26 = m2 ? v28 : 0x3f800000u; // 04594
        ex = m16; // 0459c
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v23))); // 045a0
        if (ex) v22 = asuint(fadd(asfloat(v22), asfloat(v25))); // 045a4
        if (ex) v23 = asuint(mul_legacy(asfloat(v23), asfloat(v7))); // 045a8
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v7))); // 045ac
        s16 = 0x1b6u; // 045b0
        s17 = 0xc00000u; // 045b4
        s18 = 0x14000000u; // 045bc
        if (ex) v27 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v19))); // 045c0
        if (ex) v28 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v22))); // 045c8
        s19 = 0x0u; // 045d0
        if (ex) v4 = asuint(fadd(asfloat(v4), asfloat(v16))); // 045d4
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v7))); // 045d8
        if (ex) v3 = asuint(mul_legacy(asfloat(v3), asfloat(v26))); // 045dc
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v27 = asuint(_t.x); } // 045e0
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v7))); // 045ec
        m2 = ex && (0.0f > asfloat(v27)); // 045f4
        if (ex) v29 = 0x7fffffffu & v27; // 045fc
        m16 = m0 || m2; scc = m16; // 04604
        if (ex) v28 = m16 ? 0x3f800000u : 0x0u; // 04608
        m16 = ex; // 04610
        if (ex) v30 = asuint(mul_legacy(asfloat(v28), asfloat(v12))); // 04614
        if (ex) v28 = asuint(fmad(asfloat(v16), asfloat(v24), asfloat(v4))); // 04618
        if (ex) v27 = m2 ? v8 : v30; // 04620
        ex = ex && (0xffffffffu == v11); // 04628
        j_04674 = j_04674 || (!ex); live = !(!ex); // 0462c
    }
    if (live) {
        if (ex) v26 = asuint(fadd(asfloat(s59), 1.0f)); // 04630
        if (ex) v30 = m2 ? v10 : v21; // 04638
        m18 = ex; // 04640
        if (ex) v31 = asuint(fsub(asfloat(v26), asfloat(v29))); // 04644
        if (ex) v32 = asuint(fsub(asfloat(v26), asfloat(v28))); // 04648
        if (ex) v26 = 0x3f800000u; // 0464c
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 04650
        ex = ex && (asfloat(v32) < asfloat(v30)); // 04654
        m2 = ex && (asfloat(v29) < asfloat(v28)); // 04658
        if (ex) v26 = m2 ? 0x0u : 0xbf800000u; // 04660
        if (ex) v26 = asuint(fmad(asfloat(v27), asfloat(v26), 1.0f)); // 04668
        ex = m18; // 04670
    }
    live = live || j_04674; // 04674
    if (live) {
        ex = m16 && (!ex); scc = ex; // 04674
        if (ex) v28 = asuint(fmad(asfloat(v9), asfloat(v17), asfloat(v28))); // 04678
        if (ex) v26 = asuint(mul_legacy(asfloat(v9), asfloat(v17))); // 0467c
        if (ex) v27 = asuint(fsub(1.0f, asfloat(v27))); // 04680
        if (ex) v28 = asuint(fsub(asfloat(v28), asfloat(v29))); // 04684
        m2 = ex && (abs(asfloat(v28)) < asfloat(v26)); // 04688
        if (ex) v26 = m2 ? v27 : 0x3f800000u; // 04690
        ex = m16; // 04698
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v23))); // 0469c
        if (ex) v22 = asuint(fadd(asfloat(v22), asfloat(v25))); // 046a0
        if (ex) v23 = asuint(mul_legacy(asfloat(v23), asfloat(v7))); // 046a4
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v7))); // 046a8
        s16 = 0x1b6u; // 046ac
        s17 = 0xc00000u; // 046b0
        s18 = 0x14000000u; // 046b8
        if (ex) v27 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v19))); // 046bc
        if (ex) v28 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v22))); // 046c4
        s19 = 0x0u; // 046cc
        if (ex) v4 = asuint(fadd(asfloat(v4), asfloat(v16))); // 046d0
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v7))); // 046d4
        if (ex) v3 = asuint(mul_legacy(asfloat(v3), asfloat(v26))); // 046d8
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v27 = asuint(_t.x); } // 046dc
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v7))); // 046e8
        m2 = ex && (0.0f > asfloat(v27)); // 046f0
        if (ex) v29 = 0x7fffffffu & v27; // 046f8
        m16 = m0 || m2; scc = m16; // 04700
        if (ex) v28 = m16 ? 0x3f800000u : 0x0u; // 04704
        m16 = ex; // 0470c
        if (ex) v30 = asuint(mul_legacy(asfloat(v28), asfloat(v12))); // 04710
        if (ex) v28 = asuint(fmad(asfloat(v16), asfloat(v24), asfloat(v4))); // 04714
        if (ex) v27 = m2 ? v8 : v30; // 0471c
        ex = ex && (0xffffffffu == v11); // 04724
        j_04770 = j_04770 || (!ex); live = !(!ex); // 04728
    }
    if (live) {
        if (ex) v26 = asuint(fadd(asfloat(s59), 1.0f)); // 0472c
        if (ex) v30 = m2 ? v10 : v21; // 04734
        m18 = ex; // 0473c
        if (ex) v31 = asuint(fsub(asfloat(v26), asfloat(v29))); // 04740
        if (ex) v32 = asuint(fsub(asfloat(v26), asfloat(v28))); // 04744
        if (ex) v26 = 0x3f800000u; // 04748
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 0474c
        ex = ex && (asfloat(v32) < asfloat(v30)); // 04750
        m2 = ex && (asfloat(v29) < asfloat(v28)); // 04754
        if (ex) v26 = m2 ? 0x0u : 0xbf800000u; // 0475c
        if (ex) v26 = asuint(fmad(asfloat(v27), asfloat(v26), 1.0f)); // 04764
        ex = m18; // 0476c
    }
    live = live || j_04770; // 04770
    if (live) {
        ex = m16 && (!ex); scc = ex; // 04770
        if (ex) v28 = asuint(fmad(asfloat(v9), asfloat(v17), asfloat(v28))); // 04774
        if (ex) v26 = asuint(mul_legacy(asfloat(v9), asfloat(v17))); // 04778
        if (ex) v27 = asuint(fsub(1.0f, asfloat(v27))); // 0477c
        if (ex) v28 = asuint(fsub(asfloat(v28), asfloat(v29))); // 04780
        m2 = ex && (abs(asfloat(v28)) < asfloat(v26)); // 04784
        if (ex) v26 = m2 ? v27 : 0x3f800000u; // 0478c
        ex = m16; // 04794
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v23))); // 04798
        if (ex) v22 = asuint(fadd(asfloat(v22), asfloat(v25))); // 0479c
        if (ex) v23 = asuint(mul_legacy(asfloat(v23), asfloat(v7))); // 047a0
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v7))); // 047a4
        s16 = 0x1b6u; // 047a8
        s17 = 0xc00000u; // 047ac
        s18 = 0x14000000u; // 047b4
        if (ex) v27 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v19))); // 047b8
        if (ex) v28 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v22))); // 047c0
        s19 = 0x0u; // 047c8
        if (ex) v4 = asuint(fadd(asfloat(v4), asfloat(v16))); // 047cc
        if (ex) v16 = asuint(mul_legacy(asfloat(v16), asfloat(v7))); // 047d0
        if (ex) v3 = asuint(mul_legacy(asfloat(v3), asfloat(v26))); // 047d4
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v27 = asuint(_t.x); } // 047d8
        if (ex) v17 = asuint(mul_legacy(asfloat(v17), asfloat(v7))); // 047e4
        if (ex) v26 = asuint(fmad(asfloat(v16), asfloat(v24), asfloat(v4))); // 047e8
        m2 = ex && (0.0f > asfloat(v27)); // 047f4
        if (ex) v29 = 0x7fffffffu & v27; // 047fc
        m16 = m0 || m2; scc = m16; // 04804
        if (ex) v28 = m16 ? 0x3f800000u : 0x0u; // 04808
        m16 = ex; // 04810
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v12))); // 04814
        if (ex) v27 = m2 ? v8 : v28; // 04818
        ex = ex && (0xffffffffu == v11); // 04820
        j_0486c = j_0486c || (!ex); live = !(!ex); // 04824
    }
    if (live) {
        if (ex) v28 = asuint(fadd(asfloat(s59), 1.0f)); // 04828
        if (ex) v30 = m2 ? v10 : v21; // 04830
        m18 = ex; // 04838
        if (ex) v31 = asuint(fsub(asfloat(v28), asfloat(v29))); // 0483c
        if (ex) v32 = asuint(fsub(asfloat(v28), asfloat(v26))); // 04840
        if (ex) v28 = 0x3f800000u; // 04844
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 04848
        ex = ex && (asfloat(v32) < asfloat(v30)); // 0484c
        m2 = ex && (asfloat(v29) < asfloat(v26)); // 04850
        if (ex) v26 = m2 ? 0x0u : 0xbf800000u; // 04858
        if (ex) v28 = asuint(fmad(asfloat(v27), asfloat(v26), 1.0f)); // 04860
        ex = m18; // 04868
    }
    live = live || j_0486c; // 0486c
    if (live) {
        ex = m16 && (!ex); scc = ex; // 0486c
        if (ex) v26 = asuint(fmad(asfloat(v9), asfloat(v17), asfloat(v26))); // 04870
        if (ex) v28 = asuint(mul_legacy(asfloat(v9), asfloat(v17))); // 04874
        if (ex) v27 = asuint(fsub(1.0f, asfloat(v27))); // 04878
        if (ex) v26 = asuint(fsub(asfloat(v26), asfloat(v29))); // 0487c
        m2 = ex && (abs(asfloat(v26)) < asfloat(v28)); // 04880
        if (ex) v28 = m2 ? v27 : 0x3f800000u; // 04888
        ex = m16; // 04890
        if (ex) v22 = asuint(fadd(asfloat(v22), asfloat(v25))); // 04894
        if (ex) v25 = asuint(mul_legacy(asfloat(v25), asfloat(v7))); // 04898
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v23))); // 0489c
        if (ex) v26 = asuint(mul_legacy(asfloat(v23), asfloat(v7))); // 048a0
        s16 = 0x1b6u; // 048a4
        s17 = 0xc00000u; // 048a8
        if (ex) v27 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v22))); // 048b0
        s18 = 0x14000000u; // 048b8
        if (ex) v23 = asuint(fmad(asfloat(v26), asfloat(v24), asfloat(v19))); // 048bc
        s19 = 0x0u; // 048c4
        if (ex) v3 = asuint(mul_legacy(asfloat(v3), asfloat(v28))); // 048c8
        if (ex) v28 = asuint(mul_legacy(asfloat(v17), asfloat(v7))); // 048cc
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v23), asfloat(v27)), 0.0f); v29 = asuint(_t.x); } // 048d0
        if (ex) v23 = asuint(fadd(asfloat(v4), asfloat(v16))); // 048dc
        if (ex) v27 = asuint(mul_legacy(asfloat(v16), asfloat(v7))); // 048e0
        if (ex) v4 = asuint(fmad(asfloat(v27), asfloat(v24), asfloat(v23))); // 048e4
        m2 = ex && (0.0f > asfloat(v29)); // 048f0
        if (ex) v17 = 0x7fffffffu & v29; // 048f8
        m16 = m0 || m2; scc = m16; // 04900
        if (ex) v30 = m16 ? 0x3f800000u : 0x0u; // 04904
        m16 = ex; // 0490c
        if (ex) v16 = asuint(mul_legacy(asfloat(v30), asfloat(v12))); // 04910
        if (ex) v16 = m2 ? v8 : v16; // 04914
        ex = ex && (0xffffffffu == v11); // 0491c
        j_04968 = j_04968 || (!ex); live = !(!ex); // 04920
    }
    if (live) {
        if (ex) v29 = asuint(fadd(asfloat(s59), 1.0f)); // 04924
        if (ex) v30 = m2 ? v10 : v21; // 0492c
        m18 = ex; // 04934
        if (ex) v31 = asuint(fsub(asfloat(v29), asfloat(v17))); // 04938
        if (ex) v32 = asuint(fsub(asfloat(v29), asfloat(v4))); // 0493c
        if (ex) v29 = 0x3f800000u; // 04940
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 04944
        ex = ex && (asfloat(v32) < asfloat(v30)); // 04948
        m2 = ex && (asfloat(v17) < asfloat(v4)); // 0494c
        if (ex) v17 = m2 ? 0x0u : 0xbf800000u; // 04954
        if (ex) v29 = asuint(fmad(asfloat(v16), asfloat(v17), 1.0f)); // 0495c
        ex = m18; // 04964
    }
    live = live || j_04968; // 04968
    if (live) {
        ex = m16 && (!ex); scc = ex; // 04968
        if (ex) v4 = asuint(fmad(asfloat(v9), asfloat(v28), asfloat(v4))); // 0496c
        if (ex) v29 = asuint(mul_legacy(asfloat(v9), asfloat(v28))); // 04970
        if (ex) v16 = asuint(fsub(1.0f, asfloat(v16))); // 04974
        if (ex) v4 = asuint(fsub(asfloat(v4), asfloat(v17))); // 04978
        m2 = ex && (abs(asfloat(v4)) < asfloat(v29)); // 0497c
        if (ex) v29 = m2 ? v16 : 0x3f800000u; // 04984
        ex = m16; // 0498c
        if (ex) v16 = asuint(fadd(asfloat(v19), asfloat(v26))); // 04990
        if (ex) v4 = asuint(fadd(asfloat(v22), asfloat(v25))); // 04994
        if (ex) v17 = asuint(mul_legacy(asfloat(v25), asfloat(v7))); // 04998
        if (ex) v19 = asuint(mul_legacy(asfloat(v26), asfloat(v7))); // 0499c
        s16 = 0x1b6u; // 049a0
        s17 = 0xc00000u; // 049a4
        s18 = 0x14000000u; // 049ac
        if (ex) v25 = asuint(fmad(asfloat(v17), asfloat(v24), asfloat(v4))); // 049b0
        if (ex) v22 = asuint(fmad(asfloat(v19), asfloat(v24), asfloat(v16))); // 049b8
        s19 = 0x0u; // 049c0
        if (ex) v23 = asuint(fadd(asfloat(v23), asfloat(v27))); // 049c4
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v22), asfloat(v25)), 0.0f); v26 = asuint(_t.x); } // 049c8
        if (ex) v25 = asuint(mul_legacy(asfloat(v27), asfloat(v7))); // 049d4
        if (ex) v27 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v23))); // 049d8
        m2 = ex && (0.0f > asfloat(v26)); // 049e4
        m16 = m0 || m2; scc = m16; // 049ec
        if (ex) v22 = m16 ? 0x3f800000u : 0x0u; // 049f0
        m16 = ex; // 049f8
        if (ex) v30 = asuint(mul_legacy(asfloat(v22), asfloat(v12))); // 049fc
        if (ex) v22 = asuint(mul_legacy(asfloat(v3), asfloat(v29))); // 04a00
        if (ex) v3 = asuint(mul_legacy(asfloat(v28), asfloat(v7))); // 04a04
        if (ex) v28 = 0x7fffffffu & v26; // 04a08
        if (ex) v26 = m2 ? v8 : v30; // 04a10
        ex = ex && (0xffffffffu == v11); // 04a18
        j_04a64 = j_04a64 || (!ex); live = !(!ex); // 04a1c
    }
    if (live) {
        if (ex) v29 = asuint(fadd(asfloat(s59), 1.0f)); // 04a20
        if (ex) v30 = m2 ? v10 : v21; // 04a28
        m18 = ex; // 04a30
        if (ex) v31 = asuint(fsub(asfloat(v29), asfloat(v28))); // 04a34
        if (ex) v32 = asuint(fsub(asfloat(v29), asfloat(v27))); // 04a38
        if (ex) v29 = 0x3f800000u; // 04a3c
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 04a40
        ex = ex && (asfloat(v32) < asfloat(v30)); // 04a44
        m2 = ex && (asfloat(v28) < asfloat(v27)); // 04a48
        if (ex) v27 = m2 ? 0x0u : 0xbf800000u; // 04a50
        if (ex) v29 = asuint(fmad(asfloat(v26), asfloat(v27), 1.0f)); // 04a58
        ex = m18; // 04a60
    }
    live = live || j_04a64; // 04a64
    if (live) {
        ex = m16 && (!ex); scc = ex; // 04a64
        if (ex) v27 = asuint(fmad(asfloat(v9), asfloat(v3), asfloat(v27))); // 04a68
        if (ex) v29 = asuint(mul_legacy(asfloat(v9), asfloat(v3))); // 04a6c
        if (ex) v26 = asuint(fsub(1.0f, asfloat(v26))); // 04a70
        if (ex) v27 = asuint(fsub(asfloat(v27), asfloat(v28))); // 04a74
        m2 = ex && (abs(asfloat(v27)) < asfloat(v29)); // 04a78
        if (ex) v29 = m2 ? v26 : 0x3f800000u; // 04a80
        ex = m16; // 04a88
        if (ex) v24 = asuint(mul_legacy(asfloat(v7), asfloat(v24))); // 04a8c
        s16 = 0x1b6u; // 04a90
        s17 = 0xc00000u; // 04a94
        s18 = 0x14000000u; // 04a9c
        s19 = 0x0u; // 04aa0
        if (ex) v17 = asuint(fmad(asfloat(v24), asfloat(v17), asfloat(v17))); // 04aa4
        if (ex) v19 = asuint(fmad(asfloat(v24), asfloat(v19), asfloat(v19))); // 04aa8
        if (ex) v25 = asuint(fmad(asfloat(v24), asfloat(v25), asfloat(v25))); // 04aac
        if (ex) v22 = asuint(mul_legacy(asfloat(v22), asfloat(v29))); // 04ab0
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v4))); // 04ab4
        if (ex) v16 = asuint(fadd(asfloat(v19), asfloat(v16))); // 04ab8
        if (ex) v4 = asuint(fadd(asfloat(v25), asfloat(v23))); // 04abc
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v16), asfloat(v17)), 0.0f); v16 = asuint(_t.x); } // 04ac0
        m16 = ex; // 04acc
        m2 = ex && (0.0f > asfloat(v16)); // 04ad4
        if (ex) v23 = 0x7fffffffu & v16; // 04adc
        m0 = m0 || m2; scc = m0; // 04ae4
        if (ex) v17 = m0 ? 0x3f800000u : 0x0u; // 04ae8
        if (ex) v19 = asuint(mul_legacy(asfloat(v17), asfloat(v12))); // 04af0
        if (ex) v8 = m2 ? v8 : v19; // 04af4
        ex = ex && (0xffffffffu == v11); // 04afc
        j_04b48 = j_04b48 || (!ex); live = !(!ex); // 04b00
    }
    if (live) {
        if (ex) v17 = asuint(fadd(asfloat(s59), 1.0f)); // 04b04
        if (ex) v10 = m2 ? v10 : v21; // 04b0c
        if (ex) v3 = 0x3f800000u; // 04b14
        m2 = ex; // 04b18
        if (ex) v11 = asuint(fsub(asfloat(v17), asfloat(v23))); // 04b1c
        if (ex) v12 = asuint(fsub(asfloat(v17), asfloat(v4))); // 04b20
        if (ex) v10 = asuint(mul_legacy(asfloat(v10), asfloat(v11))); // 04b24
        ex = ex && (asfloat(v12) < asfloat(v10)); // 04b28
        m0 = ex && (asfloat(v23) < asfloat(v4)); // 04b2c
        if (ex) v3 = m0 ? 0x0u : 0xbf800000u; // 04b34
        if (ex) v3 = asuint(fmad(asfloat(v8), asfloat(v3), 1.0f)); // 04b3c
        ex = m2; // 04b44
    }
    live = live || j_04b48; // 04b48
    if (live) {
        ex = m16 && (!ex); scc = ex; // 04b48
        if (ex) v3 = asuint(mul_legacy(asfloat(v3), asfloat(v7))); // 04b4c
        if (ex) v7 = asuint(fsub(1.0f, asfloat(v8))); // 04b50
        if (ex) v4 = asuint(fmad(asfloat(v9), asfloat(v3), asfloat(v4))); // 04b54
        if (ex) v3 = asuint(mul_legacy(asfloat(v9), asfloat(v3))); // 04b58
        if (ex) v4 = asuint(fsub(asfloat(v4), asfloat(v23))); // 04b5c
        m0 = ex && (abs(asfloat(v4)) < asfloat(v3)); // 04b60
        if (ex) v3 = m0 ? v7 : 0x3f800000u; // 04b68
        ex = m16; // 04b70
        if (ex) v3 = asuint(mul_legacy(asfloat(v22), asfloat(v3))); // 04b74
    }
    live = live || j_04b78; // 04b78
    if (live) {
        ex = m24 && (!ex); scc = ex; // 04b78
        j_055c4 = j_055c4 || (!ex); live = !(!ex); // 04b7c
    }
    if (live) {
        m0 = ex; // 04b80
        ex = ex && (0xffffffffu == v11); // 04b84
        j_04bc8 = j_04bc8 || (!ex); live = !(!ex); // 04b88
    }
    if (live) {
        if (ex) v16 = asuint(fadd(asfloat(s59), 1.0f)); // 04b8c
        if (ex) v31 = vcc ? v10 : v21; // 04b94
        m2 = ex; // 04b98
        if (ex) v32 = asuint(fsub(asfloat(v16), asfloat(v30))); // 04b9c
        if (ex) v33 = asuint(fsub(asfloat(v16), asfloat(v26))); // 04ba0
        if (ex) v16 = 0x3f800000u; // 04ba4
        if (ex) v31 = asuint(mul_legacy(asfloat(v31), asfloat(v32))); // 04ba8
        ex = ex && (asfloat(v33) < asfloat(v31)); // 04bac
        vcc = ex && (asfloat(v30) < asfloat(v26)); // 04bb0
        if (ex) v16 = vcc ? 0x0u : 0xbf800000u; // 04bb4
        if (ex) v16 = asuint(fmad(asfloat(v16), asfloat(v29), 1.0f)); // 04bbc
        ex = m2; // 04bc4
    }
    live = live || j_04bc8; // 04bc8
    if (live) {
        ex = m0 && (!ex); scc = ex; // 04bc8
        if (ex) v26 = asuint(fmad(asfloat(v9), asfloat(v23), asfloat(v26))); // 04bcc
        if (ex) v16 = asuint(mul_legacy(asfloat(v9), asfloat(v23))); // 04bd0
        if (ex) v29 = asuint(fsub(1.0f, asfloat(v29))); // 04bd4
        if (ex) v26 = asuint(fsub(asfloat(v26), asfloat(v30))); // 04bd8
        vcc = ex && (abs(asfloat(v26)) < asfloat(v16)); // 04bdc
        if (ex) v16 = vcc ? v29 : 0x3f800000u; // 04be4
        ex = m0; // 04be8
        if (ex) v26 = asuint(fadd(asfloat(v3), asfloat(v27))); // 04bec
        if (ex) v29 = asuint(fadd(asfloat(v4), asfloat(v28))); // 04bf0
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v7))); // 04bf4
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v7))); // 04bf8
        s0 = 0x1b6u; // 04bfc
        s1 = 0xc00000u; // 04c00
        s2 = 0x14000000u; // 04c08
        if (ex) v3 = asuint(fmad(asfloat(v27), asfloat(v24), asfloat(v26))); // 04c0c
        if (ex) v4 = asuint(fmad(asfloat(v28), asfloat(v24), asfloat(v29))); // 04c14
        s3 = 0x0u; // 04c1c
        if (ex) v25 = asuint(fadd(asfloat(v25), asfloat(v22))); // 04c20
        if (ex) v30 = asuint(mul_legacy(asfloat(v22), asfloat(v7))); // 04c24
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v3), asfloat(v4)), 0.0f); v4 = asuint(_t.x); } // 04c28
        if (ex) v3 = asuint(mul_legacy(asfloat(v23), asfloat(v7))); // 04c30
        m0 = ex; // 04c34
        if (ex) v22 = asuint(fmad(asfloat(v30), asfloat(v24), asfloat(v25))); // 04c38
        vcc = ex && (0.0f > asfloat(v4)); // 04c44
        if (ex) v23 = 0x7fffffffu & v4; // 04c48
        if (ex) v4 = vcc ? v8 : v12; // 04c50
        ex = ex && (0xffffffffu == v11); // 04c54
        j_04c98 = j_04c98 || (!ex); live = !(!ex); // 04c58
    }
    if (live) {
        if (ex) v31 = asuint(fadd(asfloat(s59), 1.0f)); // 04c5c
        if (ex) v32 = vcc ? v10 : v21; // 04c64
        m2 = ex; // 04c68
        if (ex) v33 = asuint(fsub(asfloat(v31), asfloat(v23))); // 04c6c
        if (ex) v34 = asuint(fsub(asfloat(v31), asfloat(v22))); // 04c70
        if (ex) v31 = 0x3f800000u; // 04c74
        if (ex) v32 = asuint(mul_legacy(asfloat(v32), asfloat(v33))); // 04c78
        ex = ex && (asfloat(v34) < asfloat(v32)); // 04c7c
        vcc = ex && (asfloat(v23) < asfloat(v22)); // 04c80
        if (ex) v22 = vcc ? 0x0u : 0xbf800000u; // 04c84
        if (ex) v31 = asuint(fmad(asfloat(v22), asfloat(v4), 1.0f)); // 04c8c
        ex = m2; // 04c94
    }
    live = live || j_04c98; // 04c98
    if (live) {
        ex = m0 && (!ex); scc = ex; // 04c98
        if (ex) v22 = asuint(fmad(asfloat(v9), asfloat(v3), asfloat(v22))); // 04c9c
        if (ex) v31 = asuint(mul_legacy(asfloat(v9), asfloat(v3))); // 04ca0
        if (ex) v4 = asuint(fsub(1.0f, asfloat(v4))); // 04ca4
        if (ex) v22 = asuint(fsub(asfloat(v22), asfloat(v23))); // 04ca8
        vcc = ex && (abs(asfloat(v22)) < asfloat(v31)); // 04cac
        if (ex) v31 = vcc ? v4 : 0x3f800000u; // 04cb4
        ex = m0; // 04cb8
        if (ex) v22 = asuint(fadd(asfloat(v29), asfloat(v28))); // 04cbc
        if (ex) v4 = asuint(fadd(asfloat(v26), asfloat(v27))); // 04cc0
        if (ex) v26 = asuint(mul_legacy(asfloat(v27), asfloat(v7))); // 04cc4
        if (ex) v28 = asuint(mul_legacy(asfloat(v28), asfloat(v7))); // 04cc8
        s0 = 0x1b6u; // 04ccc
        s1 = 0xc00000u; // 04cd0
        s2 = 0x14000000u; // 04cd8
        if (ex) v23 = asuint(fmad(asfloat(v26), asfloat(v24), asfloat(v4))); // 04cdc
        if (ex) v27 = asuint(fmad(asfloat(v28), asfloat(v24), asfloat(v22))); // 04ce4
        s3 = 0x0u; // 04cec
        if (ex) v29 = asuint(mul_legacy(asfloat(v30), asfloat(v7))); // 04cf0
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v23), asfloat(v27)), 0.0f); v32 = asuint(_t.x); } // 04cf4
        if (ex) v23 = asuint(fadd(asfloat(v25), asfloat(v30))); // 04d00
        if (ex) v25 = asuint(mul_legacy(asfloat(v31), asfloat(v16))); // 04d04
        if (ex) v30 = asuint(mul_legacy(asfloat(v3), asfloat(v7))); // 04d08
        m0 = ex; // 04d0c
        if (ex) v27 = asuint(fmad(asfloat(v29), asfloat(v24), asfloat(v23))); // 04d10
        vcc = ex && (0.0f > asfloat(v32)); // 04d1c
        if (ex) v16 = 0x7fffffffu & v32; // 04d20
        if (ex) v3 = vcc ? v8 : v12; // 04d28
        ex = ex && (0xffffffffu == v11); // 04d2c
        j_04d70 = j_04d70 || (!ex); live = !(!ex); // 04d30
    }
    if (live) {
        if (ex) v31 = asuint(fadd(asfloat(s59), 1.0f)); // 04d34
        if (ex) v32 = vcc ? v10 : v21; // 04d3c
        m2 = ex; // 04d40
        if (ex) v33 = asuint(fsub(asfloat(v31), asfloat(v16))); // 04d44
        if (ex) v34 = asuint(fsub(asfloat(v31), asfloat(v27))); // 04d48
        if (ex) v31 = 0x3f800000u; // 04d4c
        if (ex) v32 = asuint(mul_legacy(asfloat(v32), asfloat(v33))); // 04d50
        ex = ex && (asfloat(v34) < asfloat(v32)); // 04d54
        vcc = ex && (asfloat(v16) < asfloat(v27)); // 04d58
        if (ex) v16 = vcc ? 0x0u : 0xbf800000u; // 04d5c
        if (ex) v31 = asuint(fmad(asfloat(v16), asfloat(v3), 1.0f)); // 04d64
        ex = m2; // 04d6c
    }
    live = live || j_04d70; // 04d70
    if (live) {
        ex = m0 && (!ex); scc = ex; // 04d70
        if (ex) v27 = asuint(fmad(asfloat(v9), asfloat(v30), asfloat(v27))); // 04d74
        if (ex) v31 = asuint(mul_legacy(asfloat(v9), asfloat(v30))); // 04d78
        if (ex) v3 = asuint(fsub(1.0f, asfloat(v3))); // 04d7c
        if (ex) v16 = asuint(fsub(asfloat(v27), asfloat(v16))); // 04d80
        vcc = ex && (abs(asfloat(v16)) < asfloat(v31)); // 04d84
        if (ex) v31 = vcc ? v3 : 0x3f800000u; // 04d8c
        ex = m0; // 04d90
        if (ex) v3 = asuint(fadd(asfloat(v4), asfloat(v26))); // 04d94
        if (ex) v27 = asuint(fadd(asfloat(v22), asfloat(v28))); // 04d98
        if (ex) v4 = asuint(mul_legacy(asfloat(v26), asfloat(v7))); // 04d9c
        if (ex) v16 = asuint(mul_legacy(asfloat(v28), asfloat(v7))); // 04da0
        s0 = 0x1b6u; // 04da4
        s1 = 0xc00000u; // 04da8
        s2 = 0x14000000u; // 04db0
        if (ex) v22 = asuint(fmad(asfloat(v4), asfloat(v24), asfloat(v3))); // 04db4
        if (ex) v26 = asuint(fmad(asfloat(v16), asfloat(v24), asfloat(v27))); // 04dbc
        s3 = 0x0u; // 04dc4
        if (ex) v28 = asuint(mul_legacy(asfloat(v25), asfloat(v31))); // 04dc8
        if (ex) v25 = asuint(mul_legacy(asfloat(v30), asfloat(v7))); // 04dcc
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v22), asfloat(v26)), 0.0f); v26 = asuint(_t.x); } // 04dd0
        if (ex) v22 = asuint(fadd(asfloat(v23), asfloat(v29))); // 04ddc
        if (ex) v23 = asuint(mul_legacy(asfloat(v29), asfloat(v7))); // 04de0
        m0 = ex; // 04de4
        if (ex) v31 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v22))); // 04de8
        vcc = ex && (0.0f > asfloat(v26)); // 04df4
        if (ex) v30 = 0x7fffffffu & v26; // 04df8
        if (ex) v26 = vcc ? v8 : v12; // 04e00
        ex = ex && (0xffffffffu == v11); // 04e04
        j_04e48 = j_04e48 || (!ex); live = !(!ex); // 04e08
    }
    if (live) {
        if (ex) v29 = asuint(fadd(asfloat(s59), 1.0f)); // 04e0c
        if (ex) v32 = vcc ? v10 : v21; // 04e14
        m2 = ex; // 04e18
        if (ex) v33 = asuint(fsub(asfloat(v29), asfloat(v30))); // 04e1c
        if (ex) v34 = asuint(fsub(asfloat(v29), asfloat(v31))); // 04e20
        if (ex) v29 = 0x3f800000u; // 04e24
        if (ex) v32 = asuint(mul_legacy(asfloat(v32), asfloat(v33))); // 04e28
        ex = ex && (asfloat(v34) < asfloat(v32)); // 04e2c
        vcc = ex && (asfloat(v30) < asfloat(v31)); // 04e30
        if (ex) v29 = vcc ? 0x0u : 0xbf800000u; // 04e34
        if (ex) v29 = asuint(fmad(asfloat(v29), asfloat(v26), 1.0f)); // 04e3c
        ex = m2; // 04e44
    }
    live = live || j_04e48; // 04e48
    if (live) {
        ex = m0 && (!ex); scc = ex; // 04e48
        if (ex) v31 = asuint(fmad(asfloat(v9), asfloat(v25), asfloat(v31))); // 04e4c
        if (ex) v29 = asuint(mul_legacy(asfloat(v9), asfloat(v25))); // 04e50
        if (ex) v26 = asuint(fsub(1.0f, asfloat(v26))); // 04e54
        if (ex) v30 = asuint(fsub(asfloat(v31), asfloat(v30))); // 04e58
        vcc = ex && (abs(asfloat(v30)) < asfloat(v29)); // 04e5c
        if (ex) v29 = vcc ? v26 : 0x3f800000u; // 04e64
        ex = m0; // 04e68
        if (ex) v26 = asuint(fadd(asfloat(v3), asfloat(v4))); // 04e74
        if (ex) v27 = asuint(fadd(asfloat(v27), asfloat(v16))); // 04e78
        s0 = 0x1b6u; // 04e7c
        s1 = 0xc00000u; // 04e80
        s2 = 0x14000000u; // 04e88
        if (ex) v3 = asuint(fsub(asfloat(v17), asfloat(v26))); // 04e8c
        if (ex) v17 = asuint(fsub(asfloat(v19), asfloat(v27))); // 04e90
        s3 = 0x0u; // 04e94
        if (ex) v3 = asuint(fmad(asfloat(v3), asfloat(v24), asfloat(v26))); // 04e98
        if (ex) v17 = asuint(fmad(asfloat(v17), asfloat(v24), asfloat(v27))); // 04ea0
        if (ex) { float4 _t = tex(e_0_540).SampleLevel(samp_4, float2(asfloat(v3), asfloat(v17)), 0.0f); v3 = asuint(_t.x); } // 04eac
        vcc = ex && (0.0f > asfloat(v3)); // 04ebc
        if (ex) v3 = asuint(mul_legacy(asfloat(v28), asfloat(v29))); // 04ec0
    }
    // Unified Console Wave64 ballot @ 04ec4 (Path A: 8..11, Path B: 12..15)
    if (live && vcc) wave_flags[8u + (is_path_b ? 4u : 0u) + (gi >> 6u)] = 1u;
    GroupMemoryBarrierWithGroupSync();
    if (live) {
        scc = (wave_flags[8u + (is_path_b ? 4u : 0u) + (gi >> 6u)] != 0u); s16 = scc ? 1u : 0u; // 04ec4
        j_055c4 = j_055c4 || (!scc); live = !(!scc); // 04ec8
    }
    if (live) {
        if (ex) v28 = asuint(fmul(asfloat(v7), asfloat(v16))); // 04ecc
        if (ex) v29 = asuint(fmul(asfloat(v7), asfloat(v4))); // 04ed0
        if (ex) v19 = asuint(fadd(asfloat(v22), asfloat(v23))); // 04ed4
        if (ex) v22 = asuint(fmul(asfloat(v7), asfloat(v23))); // 04ed8
        if (ex) v17 = asuint(fmad(asfloat(v28), asfloat(v24), asfloat(v27))); // 04edc
        if (ex) v16 = asuint(fmad(asfloat(v29), asfloat(v24), asfloat(v26))); // 04ee4
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v16), asfloat(v17)), 0.0f); v17 = asuint(_t.x); } // 04eec
        if (ex) v16 = asuint(fmad(asfloat(v22), asfloat(v24), asfloat(v19))); // 04ef4
        m0 = ex; // 04efc
        vcc = ex && (0.0f > asfloat(v17)); // 04f04
        if (ex) v23 = 0x7fffffffu & v17; // 04f08
        if (ex) v4 = vcc ? 0x3f800000u : 0x0u; // 04f10
        if (ex) v30 = asuint(mul_legacy(asfloat(v4), asfloat(v12))); // 04f18
        if (ex) v4 = asuint(fmul(asfloat(v7), asfloat(v25))); // 04f1c
        if (ex) v17 = vcc ? v8 : v30; // 04f20
        ex = ex && (0xffffffffu == v11); // 04f24
        j_04f68 = j_04f68 || (!ex); live = !(!ex); // 04f28
    }
    if (live) {
        if (ex) v25 = asuint(fadd(asfloat(s59), 1.0f)); // 04f2c
        if (ex) v30 = vcc ? v10 : v21; // 04f34
        m2 = ex; // 04f38
        if (ex) v31 = asuint(fsub(asfloat(v25), asfloat(v23))); // 04f3c
        if (ex) v25 = asuint(fsub(asfloat(v25), asfloat(v16))); // 04f40
        if (ex) v31 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 04f44
        if (ex) v30 = 0x3f800000u; // 04f48
        ex = ex && (asfloat(v25) < asfloat(v31)); // 04f4c
        vcc = ex && (asfloat(v23) < asfloat(v16)); // 04f50
        if (ex) v16 = vcc ? 0x0u : 0xbf800000u; // 04f54
        if (ex) v30 = asuint(fmad(asfloat(v17), asfloat(v16), 1.0f)); // 04f5c
        ex = m2; // 04f64
    }
    live = live || j_04f68; // 04f68
    if (live) {
        ex = m0 && (!ex); scc = ex; // 04f68
        if (ex) v16 = asuint(fmad(asfloat(v4), asfloat(v9), asfloat(v16))); // 04f6c
        if (ex) v25 = asuint(mul_legacy(asfloat(v4), asfloat(v9))); // 04f70
        if (ex) v17 = asuint(fsub(1.0f, asfloat(v17))); // 04f74
        if (ex) v16 = asuint(fsub(asfloat(v16), asfloat(v23))); // 04f78
        vcc = ex && (abs(asfloat(v16)) < asfloat(v25)); // 04f7c
        if (ex) v30 = vcc ? v17 : 0x3f800000u; // 04f84
        ex = m0; // 04f88
        if (ex) v16 = asuint(fadd(asfloat(v26), asfloat(v29))); // 04f8c
        if (ex) v25 = asuint(fmul(asfloat(v7), asfloat(v29))); // 04f90
        if (ex) v17 = asuint(fadd(asfloat(v27), asfloat(v28))); // 04f94
        if (ex) v23 = asuint(fmul(asfloat(v7), asfloat(v28))); // 04f98
        s0 = 0x1b6u; // 04f9c
        s1 = 0xc00000u; // 04fa0
        if (ex) v26 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v16))); // 04fa8
        s2 = 0x14000000u; // 04fb0
        if (ex) v27 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v17))); // 04fb4
        s3 = 0x0u; // 04fbc
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 04fc0
        if (ex) v22 = asuint(fmul(asfloat(v7), asfloat(v22))); // 04fc4
        if (ex) v3 = asuint(mul_legacy(asfloat(v30), asfloat(v3))); // 04fc8
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v27)), 0.0f); v26 = asuint(_t.x); } // 04fcc
        if (ex) v4 = asuint(fmul(asfloat(v7), asfloat(v4))); // 04fd8
        m0 = ex; // 04fdc
        if (ex) v28 = asuint(fmad(asfloat(v22), asfloat(v24), asfloat(v19))); // 04fe0
        vcc = ex && (0.0f > asfloat(v26)); // 04fec
        if (ex) v29 = 0x7fffffffu & v26; // 04ff0
        if (ex) v27 = vcc ? 0x3f800000u : 0x0u; // 04ff8
        if (ex) v27 = asuint(mul_legacy(asfloat(v27), asfloat(v12))); // 05000
        if (ex) v27 = vcc ? v8 : v27; // 05004
        ex = ex && (0xffffffffu == v11); // 05008
        j_0504c = j_0504c || (!ex); live = !(!ex); // 0500c
    }
    if (live) {
        if (ex) v26 = asuint(fadd(asfloat(s59), 1.0f)); // 05010
        if (ex) v30 = vcc ? v10 : v21; // 05018
        m2 = ex; // 0501c
        if (ex) v31 = asuint(fsub(asfloat(v26), asfloat(v29))); // 05020
        if (ex) v32 = asuint(fsub(asfloat(v26), asfloat(v28))); // 05024
        if (ex) v26 = 0x3f800000u; // 05028
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 0502c
        ex = ex && (asfloat(v32) < asfloat(v30)); // 05030
        vcc = ex && (asfloat(v29) < asfloat(v28)); // 05034
        if (ex) v26 = vcc ? 0x0u : 0xbf800000u; // 05038
        if (ex) v26 = asuint(fmad(asfloat(v27), asfloat(v26), 1.0f)); // 05040
        ex = m2; // 05048
    }
    live = live || j_0504c; // 0504c
    if (live) {
        ex = m0 && (!ex); scc = ex; // 0504c
        if (ex) v28 = asuint(fmad(asfloat(v4), asfloat(v9), asfloat(v28))); // 05050
        if (ex) v26 = asuint(mul_legacy(asfloat(v4), asfloat(v9))); // 05054
        if (ex) v27 = asuint(fsub(1.0f, asfloat(v27))); // 05058
        if (ex) v28 = asuint(fsub(asfloat(v28), asfloat(v29))); // 0505c
        vcc = ex && (abs(asfloat(v28)) < asfloat(v26)); // 05060
        if (ex) v26 = vcc ? v27 : 0x3f800000u; // 05068
        ex = m0; // 0506c
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v25))); // 05070
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v23))); // 05074
        if (ex) v25 = asuint(fmul(asfloat(v7), asfloat(v25))); // 05078
        if (ex) v23 = asuint(fmul(asfloat(v7), asfloat(v23))); // 0507c
        s0 = 0x1b6u; // 05080
        s1 = 0xc00000u; // 05084
        s2 = 0x14000000u; // 0508c
        if (ex) v27 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v16))); // 05090
        if (ex) v28 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v17))); // 05098
        s3 = 0x0u; // 050a0
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 050a4
        if (ex) v22 = asuint(fmul(asfloat(v7), asfloat(v22))); // 050a8
        if (ex) v3 = asuint(mul_legacy(asfloat(v26), asfloat(v3))); // 050ac
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v27 = asuint(_t.x); } // 050b0
        if (ex) v4 = asuint(fmul(asfloat(v7), asfloat(v4))); // 050bc
        m0 = ex; // 050c0
        vcc = ex && (0.0f > asfloat(v27)); // 050c8
        if (ex) v29 = 0x7fffffffu & v27; // 050cc
        if (ex) v28 = vcc ? 0x3f800000u : 0x0u; // 050d4
        if (ex) v30 = asuint(mul_legacy(asfloat(v28), asfloat(v12))); // 050dc
        if (ex) v28 = asuint(fmad(asfloat(v22), asfloat(v24), asfloat(v19))); // 050e0
        if (ex) v27 = vcc ? v8 : v30; // 050e8
        ex = ex && (0xffffffffu == v11); // 050ec
        j_05130 = j_05130 || (!ex); live = !(!ex); // 050f0
    }
    if (live) {
        if (ex) v26 = asuint(fadd(asfloat(s59), 1.0f)); // 050f4
        if (ex) v30 = vcc ? v10 : v21; // 050fc
        m2 = ex; // 05100
        if (ex) v31 = asuint(fsub(asfloat(v26), asfloat(v29))); // 05104
        if (ex) v32 = asuint(fsub(asfloat(v26), asfloat(v28))); // 05108
        if (ex) v26 = 0x3f800000u; // 0510c
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 05110
        ex = ex && (asfloat(v32) < asfloat(v30)); // 05114
        vcc = ex && (asfloat(v29) < asfloat(v28)); // 05118
        if (ex) v26 = vcc ? 0x0u : 0xbf800000u; // 0511c
        if (ex) v26 = asuint(fmad(asfloat(v27), asfloat(v26), 1.0f)); // 05124
        ex = m2; // 0512c
    }
    live = live || j_05130; // 05130
    if (live) {
        ex = m0 && (!ex); scc = ex; // 05130
        if (ex) v28 = asuint(fmad(asfloat(v4), asfloat(v9), asfloat(v28))); // 05134
        if (ex) v26 = asuint(mul_legacy(asfloat(v4), asfloat(v9))); // 05138
        if (ex) v27 = asuint(fsub(1.0f, asfloat(v27))); // 0513c
        if (ex) v28 = asuint(fsub(asfloat(v28), asfloat(v29))); // 05140
        vcc = ex && (abs(asfloat(v28)) < asfloat(v26)); // 05144
        if (ex) v26 = vcc ? v27 : 0x3f800000u; // 0514c
        ex = m0; // 05150
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v25))); // 05154
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v23))); // 05158
        if (ex) v25 = asuint(fmul(asfloat(v7), asfloat(v25))); // 0515c
        if (ex) v23 = asuint(fmul(asfloat(v7), asfloat(v23))); // 05160
        s0 = 0x1b6u; // 05164
        s1 = 0xc00000u; // 05168
        s2 = 0x14000000u; // 05170
        if (ex) v27 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v16))); // 05174
        if (ex) v28 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v17))); // 0517c
        s3 = 0x0u; // 05184
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 05188
        if (ex) v22 = asuint(fmul(asfloat(v7), asfloat(v22))); // 0518c
        if (ex) v3 = asuint(mul_legacy(asfloat(v26), asfloat(v3))); // 05190
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v27 = asuint(_t.x); } // 05194
        if (ex) v4 = asuint(fmul(asfloat(v7), asfloat(v4))); // 051a0
        m0 = ex; // 051a4
        vcc = ex && (0.0f > asfloat(v27)); // 051ac
        if (ex) v29 = 0x7fffffffu & v27; // 051b0
        if (ex) v28 = vcc ? 0x3f800000u : 0x0u; // 051b8
        if (ex) v30 = asuint(mul_legacy(asfloat(v28), asfloat(v12))); // 051c0
        if (ex) v28 = asuint(fmad(asfloat(v22), asfloat(v24), asfloat(v19))); // 051c4
        if (ex) v27 = vcc ? v8 : v30; // 051cc
        ex = ex && (0xffffffffu == v11); // 051d0
        j_05214 = j_05214 || (!ex); live = !(!ex); // 051d4
    }
    if (live) {
        if (ex) v26 = asuint(fadd(asfloat(s59), 1.0f)); // 051d8
        if (ex) v30 = vcc ? v10 : v21; // 051e0
        m2 = ex; // 051e4
        if (ex) v31 = asuint(fsub(asfloat(v26), asfloat(v29))); // 051e8
        if (ex) v32 = asuint(fsub(asfloat(v26), asfloat(v28))); // 051ec
        if (ex) v26 = 0x3f800000u; // 051f0
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 051f4
        ex = ex && (asfloat(v32) < asfloat(v30)); // 051f8
        vcc = ex && (asfloat(v29) < asfloat(v28)); // 051fc
        if (ex) v26 = vcc ? 0x0u : 0xbf800000u; // 05200
        if (ex) v26 = asuint(fmad(asfloat(v27), asfloat(v26), 1.0f)); // 05208
        ex = m2; // 05210
    }
    live = live || j_05214; // 05214
    if (live) {
        ex = m0 && (!ex); scc = ex; // 05214
        if (ex) v28 = asuint(fmad(asfloat(v4), asfloat(v9), asfloat(v28))); // 05218
        if (ex) v26 = asuint(mul_legacy(asfloat(v4), asfloat(v9))); // 0521c
        if (ex) v27 = asuint(fsub(1.0f, asfloat(v27))); // 05220
        if (ex) v28 = asuint(fsub(asfloat(v28), asfloat(v29))); // 05224
        vcc = ex && (abs(asfloat(v28)) < asfloat(v26)); // 05228
        if (ex) v26 = vcc ? v27 : 0x3f800000u; // 05230
        ex = m0; // 05234
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v25))); // 05238
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v23))); // 0523c
        if (ex) v25 = asuint(fmul(asfloat(v7), asfloat(v25))); // 05240
        if (ex) v23 = asuint(fmul(asfloat(v7), asfloat(v23))); // 05244
        s0 = 0x1b6u; // 05248
        s1 = 0xc00000u; // 0524c
        s2 = 0x14000000u; // 05254
        if (ex) v27 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v16))); // 05258
        if (ex) v28 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v17))); // 05260
        s3 = 0x0u; // 05268
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 0526c
        if (ex) v22 = asuint(fmul(asfloat(v7), asfloat(v22))); // 05270
        if (ex) v3 = asuint(mul_legacy(asfloat(v26), asfloat(v3))); // 05274
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v28 = asuint(_t.x); } // 05278
        if (ex) v4 = asuint(fmul(asfloat(v7), asfloat(v4))); // 05284
        m0 = ex; // 05288
        vcc = ex && (0.0f > asfloat(v28)); // 05290
        if (ex) v29 = 0x7fffffffu & v28; // 05294
        if (ex) v27 = vcc ? 0x3f800000u : 0x0u; // 0529c
        if (ex) v30 = asuint(mul_legacy(asfloat(v27), asfloat(v12))); // 052a4
        if (ex) v27 = asuint(fmad(asfloat(v22), asfloat(v24), asfloat(v19))); // 052a8
        if (ex) v28 = vcc ? v8 : v30; // 052b0
        ex = ex && (0xffffffffu == v11); // 052b4
        j_052f8 = j_052f8 || (!ex); live = !(!ex); // 052b8
    }
    if (live) {
        if (ex) v26 = asuint(fadd(asfloat(s59), 1.0f)); // 052bc
        if (ex) v30 = vcc ? v10 : v21; // 052c4
        m2 = ex; // 052c8
        if (ex) v31 = asuint(fsub(asfloat(v26), asfloat(v29))); // 052cc
        if (ex) v32 = asuint(fsub(asfloat(v26), asfloat(v27))); // 052d0
        if (ex) v26 = 0x3f800000u; // 052d4
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 052d8
        ex = ex && (asfloat(v32) < asfloat(v30)); // 052dc
        vcc = ex && (asfloat(v29) < asfloat(v27)); // 052e0
        if (ex) v26 = vcc ? 0x0u : 0xbf800000u; // 052e4
        if (ex) v26 = asuint(fmad(asfloat(v28), asfloat(v26), 1.0f)); // 052ec
        ex = m2; // 052f4
    }
    live = live || j_052f8; // 052f8
    if (live) {
        ex = m0 && (!ex); scc = ex; // 052f8
        if (ex) v27 = asuint(fmad(asfloat(v4), asfloat(v9), asfloat(v27))); // 052fc
        if (ex) v26 = asuint(mul_legacy(asfloat(v4), asfloat(v9))); // 05300
        if (ex) v28 = asuint(fsub(1.0f, asfloat(v28))); // 05304
        if (ex) v27 = asuint(fsub(asfloat(v27), asfloat(v29))); // 05308
        vcc = ex && (abs(asfloat(v27)) < asfloat(v26)); // 0530c
        if (ex) v26 = vcc ? v28 : 0x3f800000u; // 05314
        ex = m0; // 05318
        if (ex) v16 = asuint(fadd(asfloat(v16), asfloat(v25))); // 0531c
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v23))); // 05320
        if (ex) v25 = asuint(fmul(asfloat(v7), asfloat(v25))); // 05324
        if (ex) v23 = asuint(fmul(asfloat(v7), asfloat(v23))); // 05328
        s0 = 0x1b6u; // 0532c
        s1 = 0xc00000u; // 05330
        s2 = 0x14000000u; // 05338
        if (ex) v27 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v16))); // 0533c
        if (ex) v28 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v17))); // 05344
        s3 = 0x0u; // 0534c
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 05350
        if (ex) v22 = asuint(fmul(asfloat(v7), asfloat(v22))); // 05354
        if (ex) v3 = asuint(mul_legacy(asfloat(v26), asfloat(v3))); // 05358
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v27), asfloat(v28)), 0.0f); v27 = asuint(_t.x); } // 0535c
        if (ex) v4 = asuint(fmul(asfloat(v7), asfloat(v4))); // 05368
        m0 = ex; // 0536c
        if (ex) v29 = asuint(fmad(asfloat(v22), asfloat(v24), asfloat(v19))); // 05370
        vcc = ex && (0.0f > asfloat(v27)); // 0537c
        if (ex) v28 = vcc ? 0x3f800000u : 0x0u; // 05380
        if (ex) v30 = asuint(mul_legacy(asfloat(v28), asfloat(v12))); // 05388
        if (ex) v28 = 0x7fffffffu & v27; // 0538c
        if (ex) v26 = vcc ? v8 : v30; // 05394
        ex = ex && (0xffffffffu == v11); // 05398
        j_053dc = j_053dc || (!ex); live = !(!ex); // 0539c
    }
    if (live) {
        if (ex) v27 = asuint(fadd(asfloat(s59), 1.0f)); // 053a0
        if (ex) v30 = vcc ? v10 : v21; // 053a8
        m2 = ex; // 053ac
        if (ex) v31 = asuint(fsub(asfloat(v27), asfloat(v28))); // 053b0
        if (ex) v32 = asuint(fsub(asfloat(v27), asfloat(v29))); // 053b4
        if (ex) v27 = 0x3f800000u; // 053b8
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 053bc
        ex = ex && (asfloat(v32) < asfloat(v30)); // 053c0
        vcc = ex && (asfloat(v28) < asfloat(v29)); // 053c4
        if (ex) v27 = vcc ? 0x0u : 0xbf800000u; // 053c8
        if (ex) v27 = asuint(fmad(asfloat(v26), asfloat(v27), 1.0f)); // 053d0
        ex = m2; // 053d8
    }
    live = live || j_053dc; // 053dc
    if (live) {
        ex = m0 && (!ex); scc = ex; // 053dc
        if (ex) v29 = asuint(fmad(asfloat(v4), asfloat(v9), asfloat(v29))); // 053e0
        if (ex) v27 = asuint(mul_legacy(asfloat(v4), asfloat(v9))); // 053e4
        if (ex) v26 = asuint(fsub(1.0f, asfloat(v26))); // 053e8
        if (ex) v28 = asuint(fsub(asfloat(v29), asfloat(v28))); // 053ec
        vcc = ex && (abs(asfloat(v28)) < asfloat(v27)); // 053f0
        if (ex) v27 = vcc ? v26 : 0x3f800000u; // 053f8
        ex = m0; // 053fc
        if (ex) v26 = asuint(fadd(asfloat(v16), asfloat(v25))); // 05400
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v23))); // 05404
        if (ex) v25 = asuint(fmul(asfloat(v7), asfloat(v25))); // 05408
        if (ex) v23 = asuint(fmul(asfloat(v7), asfloat(v23))); // 0540c
        s0 = 0x1b6u; // 05410
        s1 = 0xc00000u; // 05414
        s2 = 0x14000000u; // 0541c
        if (ex) v16 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v26))); // 05420
        if (ex) v28 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v17))); // 05428
        s3 = 0x0u; // 05430
        if (ex) v19 = asuint(fadd(asfloat(v19), asfloat(v22))); // 05434
        if (ex) v22 = asuint(fmul(asfloat(v7), asfloat(v22))); // 05438
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v16), asfloat(v28)), 0.0f); v29 = asuint(_t.x); } // 0543c
        m0 = ex; // 0544c
        if (ex) v28 = asuint(fmad(asfloat(v22), asfloat(v24), asfloat(v19))); // 05450
        vcc = ex && (0.0f > asfloat(v29)); // 0545c
        if (ex) v29 = 0x7fffffffu & v29; // 05460
        if (ex) v16 = vcc ? 0x3f800000u : 0x0u; // 05468
        if (ex) v30 = asuint(mul_legacy(asfloat(v16), asfloat(v12))); // 05470
        if (ex) v16 = asuint(mul_legacy(asfloat(v27), asfloat(v3))); // 05474
        if (ex) v3 = asuint(fmul(asfloat(v7), asfloat(v4))); // 05478
        if (ex) v27 = vcc ? v8 : v30; // 0547c
        ex = ex && (0xffffffffu == v11); // 05480
        j_054c4 = j_054c4 || (!ex); live = !(!ex); // 05484
    }
    if (live) {
        if (ex) v4 = asuint(fadd(asfloat(s59), 1.0f)); // 05488
        if (ex) v30 = vcc ? v10 : v21; // 05490
        m2 = ex; // 05494
        if (ex) v31 = asuint(fsub(asfloat(v4), asfloat(v29))); // 05498
        if (ex) v32 = asuint(fsub(asfloat(v4), asfloat(v28))); // 0549c
        if (ex) v4 = 0x3f800000u; // 054a0
        if (ex) v30 = asuint(mul_legacy(asfloat(v30), asfloat(v31))); // 054a4
        ex = ex && (asfloat(v32) < asfloat(v30)); // 054a8
        vcc = ex && (asfloat(v29) < asfloat(v28)); // 054ac
        if (ex) v4 = vcc ? 0x0u : 0xbf800000u; // 054b0
        if (ex) v4 = asuint(fmad(asfloat(v27), asfloat(v4), 1.0f)); // 054b8
        ex = m2; // 054c0
    }
    live = live || j_054c4; // 054c4
    if (live) {
        ex = m0 && (!ex); scc = ex; // 054c4
        if (ex) v28 = asuint(fmad(asfloat(v3), asfloat(v9), asfloat(v28))); // 054c8
        if (ex) v4 = asuint(mul_legacy(asfloat(v3), asfloat(v9))); // 054cc
        if (ex) v27 = asuint(fsub(1.0f, asfloat(v27))); // 054d0
        if (ex) v28 = asuint(fsub(asfloat(v28), asfloat(v29))); // 054d4
        vcc = ex && (abs(asfloat(v28)) < asfloat(v4)); // 054d8
        if (ex) v4 = vcc ? v27 : 0x3f800000u; // 054e0
        ex = m0; // 054e4
        if (ex) v26 = asuint(fadd(asfloat(v26), asfloat(v25))); // 054e8
        if (ex) v17 = asuint(fadd(asfloat(v17), asfloat(v23))); // 054ec
        if (ex) v25 = asuint(fmul(asfloat(v7), asfloat(v25))); // 054f0
        if (ex) v23 = asuint(fmul(asfloat(v7), asfloat(v23))); // 054f4
        s0 = 0x1b6u; // 054f8
        s1 = 0xc00000u; // 054fc
        s2 = 0x14000000u; // 05504
        if (ex) v26 = asuint(fmad(asfloat(v25), asfloat(v24), asfloat(v26))); // 05508
        if (ex) v17 = asuint(fmad(asfloat(v23), asfloat(v24), asfloat(v17))); // 0550c
        s3 = 0x0u; // 05510
        if (ex) v4 = asuint(mul_legacy(asfloat(v4), asfloat(v16))); // 05514
        if (ex) { float4 _t = heap_texture(heap0_slot).SampleLevel(samp_4, float2(asfloat(v26), asfloat(v17)), 0.0f); v23 = asuint(_t.x); } // 05518
        if (ex) v17 = asuint(fadd(asfloat(v19), asfloat(v22))); // 05524
        if (ex) v19 = asuint(fmul(asfloat(v7), asfloat(v22))); // 05528
        m0 = ex; // 0552c
        if (ex) v17 = asuint(fmad(asfloat(v19), asfloat(v24), asfloat(v17))); // 05530
        vcc = ex && (0.0f > asfloat(v23)); // 05538
        if (ex) v25 = vcc ? 0x3f800000u : 0x0u; // 0553c
        if (ex) v22 = asuint(mul_legacy(asfloat(v25), asfloat(v12))); // 05544
        if (ex) v12 = 0x7fffffffu & v23; // 05548
        if (ex) v8 = vcc ? v8 : v22; // 05550
        ex = ex && (0xffffffffu == v11); // 05554
        j_05598 = j_05598 || (!ex); live = !(!ex); // 05558
    }
    if (live) {
        if (ex) v3 = asuint(fadd(asfloat(s59), 1.0f)); // 0555c
        if (ex) v7 = vcc ? v10 : v21; // 05564
        m2 = ex; // 05568
        if (ex) v9 = asuint(fsub(asfloat(v3), asfloat(v12))); // 0556c
        if (ex) v10 = asuint(fsub(asfloat(v3), asfloat(v17))); // 05570
        if (ex) v3 = 0x3f800000u; // 05574
        if (ex) v7 = asuint(mul_legacy(asfloat(v7), asfloat(v9))); // 05578
        ex = ex && (asfloat(v10) < asfloat(v7)); // 0557c
        vcc = ex && (asfloat(v12) < asfloat(v17)); // 05580
        if (ex) v3 = vcc ? 0x0u : 0xbf800000u; // 05584
        if (ex) v3 = asuint(fmad(asfloat(v8), asfloat(v3), 1.0f)); // 0558c
        ex = m2; // 05594
    }
    live = live || j_05598; // 05598
    if (live) {
        ex = m0 && (!ex); scc = ex; // 05598
        if (ex) v3 = asuint(fmul(asfloat(v7), asfloat(v3))); // 0559c
        if (ex) v8 = asuint(fsub(1.0f, asfloat(v8))); // 055a0
        if (ex) v17 = asuint(fmad(asfloat(v3), asfloat(v9), asfloat(v17))); // 055a4
        if (ex) v10 = asuint(mul_legacy(asfloat(v3), asfloat(v9))); // 055a8
        if (ex) v7 = asuint(fsub(asfloat(v17), asfloat(v12))); // 055ac
        vcc = ex && (abs(asfloat(v7)) < asfloat(v10)); // 055b0
        if (ex) v3 = vcc ? v8 : 0x3f800000u; // 055b8
        ex = m0; // 055bc
        if (ex) v3 = asuint(mul_legacy(asfloat(v3), asfloat(v4))); // 055c0
    }
    live = live || j_055c4; // 055c4
    if (live) {
        ex = m24; // 055c4
        if (ex) v4 = asuint(fadd(-1.0f, asfloat(v3))); // 055c8
        if (ex) v2 = asuint(saturate(mul_legacy(asfloat(v6), asfloat(v2)))); // 055cc
        if (ex) v5 = asuint(fmad(asfloat(v4), asfloat(v5), 1.0f)); // 055d4
        if (ex) v3 = asuint(fsub(asfloat(v3), asfloat(v5))); // 055dc
        if (ex) v5 = asuint(saturate(fmad(asfloat(v3), asfloat(v2), asfloat(v5)))); // 055e0
        if (ex) v20 = asuint(mul_legacy(asfloat(v5), asfloat(v20))); // 055e8
    }
    live = live || j_055ec; // 055ec
    if (live) {
        ex = m28; // 055ec
        if (ex) v2 = asuint(fsub(1.0f, asfloat(v20))); // 055f8
        if (ex) v3 = asuint(fsub(1.0f, asfloat(v13))); // 055fc
        if (ex) v4 = asuint(fsub(1.0f, asfloat(v14))); // 05600
        if (ex) v5 = asuint(fsub(1.0f, asfloat(v15))); // 05604
        { s0 = cb128_rows[s128 + 5u][2]; } // 0560c (dcb128)
        if (ex) v20 = asuint(fmad(asfloat(s0), asfloat(v2), asfloat(v20))); // 05618
        if (ex) v13 = asuint(fmad(asfloat(s0), asfloat(v3), asfloat(v13))); // 0561c
        if (ex) v14 = asuint(fmad(asfloat(s0), asfloat(v4), asfloat(v14))); // 05620
        if (ex) v15 = asuint(fmad(asfloat(s0), asfloat(v5), asfloat(v15))); // 05624
    }
    live = live || j_09be4; // 09be4
    if (live) {
        ex = m64; // 09be4
        if (ex) v2 = asuint(sqrt_(asfloat(v20))); // 09bfc
        vcc = ex && (0xffffffffu == v18); // 09c00
        if (ex) v16 = v13; // 09c04
        scc = vcc; s0 = scc ? 1u : 0u; // 09c08
        if (ex) v3 = v2; // 09c0c
        if (ex) v4 = v2; // 09c10
        if (ex) v5 = v2; // 09c14
        if (ex) rwtex(list_word(0u, 0x7e0u))[uint2(v0, v1)] = asfloat(uint4(v2, v3, v4, v5)); // 09c1c
        if (ex) rwtex(list_word(0u, 0x7c0u))[uint2(v0, v1)] = asfloat(uint4(v13, v14, v15, v16)); // 09c24
    }

    // ---- 0x9c08-0x9cdc: epilogue tile flag mark ----
    bool mark = live && (vcc);
    if (WaveActiveAnyTrue(mark) && WaveIsFirstLane())
    {
        uint2 wh = raw_const(e_1_80, sh_1_80, 0x44u);
        uint2 wh_d = view_dword2(wh, 0u);
        uint nx = (uint(asfloat(wh_d.x)) + 15u) >> 4u;
        uint ny = (uint(asfloat(wh_d.y)) + 15u) >> 4u;
        uint i = (nx * (s86 >> 4u) + (s87 >> 4u)) + ((ny * nx) << 1u);
        uint e_780 = list_word(0u, 0x780u);
        uint w = typed_rw_x(e_780, i) | 0x4000u;
        typed_rw_store(e_780, i, w);
    }
}
