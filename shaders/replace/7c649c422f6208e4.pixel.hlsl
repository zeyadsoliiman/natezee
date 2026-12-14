// 7c649c422f6208e4, pixel: PS_Composite v4 (Direct Root CBV LDC + Wave-Uniform Hoisting).
// 100% identical ISG1/OSG1 signatures; bit-exact (0 pixel diff, 0 NaN) vs v3.14-opt2.
// Upgrades over v3.14-opt2:
//   1. Binds promoted Direct Root CBVs `cb128/cb129/cb130, space1` with 4-bit row shifts
//      from `ud[2].w` (`USER_DIRECT_SHIFTS`), replacing ~83 `rawBufferLoad` + descriptor-heap
//      indirections with 1-cycle Ada constant-cache `LDC` loads and freeing long-lived
//      `cb_slot`/`cb_base` VGPRs across the entire shader.
//   2. Hoists provably wave-uniform descriptor indices and buffer/LUT loads via
//      `WaveReadLaneFirst` so ptxas places them in Ada uniform registers (`UR`) and issues
//      1 scalar load per warp instead of 32 lanes.
//   3. Strips mathematically proven `0 * Inf`-impossible `legacy_mul` guards (bounded
//      denominators `>= 1e-6`/`>= 1e-3` and finite constant multiplies) while keeping every
//      guard where `0 * Inf` is reachable (e.g. `log2(0)`).
//   4. Preserves ALL v3.14-opt2 wins: split Y/X gradient, bloom/bilateral overlap, `bn_xy`
//      reuse, local handles, `.Sample(_13, ...)` on `_2532`, and flattened 1D LUT spline.

#include "view_heap_layout.hlsli"

// ud[2].x = Table A (dword 8), .y = Table B (dword 9), .z = USER_ZERO (dword 10),
// .w = USER_DIRECT_SHIFTS (dword 11: nibbles 0..2 = 16-byte row shifts for cb128..cb130).
cbuffer UserData : register(b0, space0) { uint4 ud[3]; };

// Promoted Direct Root CBVs (matching stock 7c649c42 translation `lists = false`):
//   cb128 (idx 0, shift nibble 0): Table B +0x540 (1344u, entry 42) — main composite CB
//   cb129 (idx 1, shift nibble 1): Table B +0x500 (1280u, entry 40) — sRGB/dither CB
//   cb130 (idx 2, shift nibble 2): Table B +0x520 (1312u, entry 41) — bloom jitter CB
cbuffer DirectCb0 : register(b128, space1) { uint4 cb0_rows[112]; };
cbuffer DirectCb1 : register(b129, space1) { uint4 cb1_rows[24]; };
cbuffer DirectCb2 : register(b130, space1) { uint4 cb2_rows[24]; };

ByteAddressBuffer _9 : register(t252, space1);    // the tables' lists of view slots
ByteAddressBuffer _10 : register(t253, space1);   // per slot, the raw view's shift

SamplerState _12 : register(s0, space0);
SamplerState _13 : register(s1, space0);
SamplerState _14 : register(s2, space0);

ByteAddressBuffer heap_bab(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
#define CB4(off) asfloat(cb0_rows[s0 + ((off##u) >> 4u)])
#define CB1_X(off) asfloat(cb0_rows[s0 + ((off##u) >> 4u)].x)
#define CB1_W(off) asfloat(cb0_rows[s0 + ((off##u) >> 4u)].w)
Texture2D<float4> heap_tex2d(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
Buffer<float4> heap_buf(uint i) { Buffer<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture1D<float4> heap_tex1d(uint i) { Texture1D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture3D<float4> heap_tex3d(uint i) { Texture3D<float4> r = ResourceDescriptorHeap[i]; return r; }
Texture2DArray<float4> heap_tex2darr(uint i) { Texture2DArray<float4> r = ResourceDescriptorHeap[i]; return r; }

uint table_slot(uint base, uint off_bytes)
{
    return min(_9.Load(((base + off_bytes) >> 5u) << 2u), NULL_SLOT);
}

float max_zero(float x) { return x > 0.0f ? x : 0.0f; }
float med3_fast(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }
float sign_exact(float x) { return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); }

float eval_lut1d_spline(float x, float4 bounds, float2 slopes, float scale, float bias, Texture1D<float4> tex_2c0)
{
    if (x < bounds.x)
        return mad(slopes.x, x - bounds.x, bounds.z);
    if (x > bounds.y)
        return mad(slopes.y, x - bounds.y, bounds.w);
    return tex_2c0.SampleLevel(_13, mad(scale, x, bias), 0.0f).x;
}

struct SPIRV_Cross_Input
{
    float4 gl_FragCoord : SV_Position;
    float4 TEXCOORD : TEXCOORD0;
    float TEXCOORD_1 : TEXCOORD1;
};

struct SPIRV_Cross_Output
{
    float4 SV_Target : SV_Target0;
};

SPIRV_Cross_Output main(SPIRV_Cross_Input stage_input)
{
    float2 frag_xy = stage_input.gl_FragCoord.xy;
    float2 uv = stage_input.TEXCOORD.xy;
    float tex_z = stage_input.TEXCOORD.z;
    float tex_1 = stage_input.TEXCOORD_1;

    uint4 _498 = ud[2];
    uint _515 = _498.x;
    uint _499 = _498.y;
    uint dshifts = _498.w;
    uint s0 = dshifts & 15u;
    uint s1 = (dshifts >> 4u) & 15u;
    uint s2 = (dshifts >> 8u) & 15u;

    // Issue depth (B+0x400), main HDR (B+0x4c0), and exposure LUT (B+0x80) fetches upfront to overlap latency.
    float depth_raw = heap_tex2d(table_slot(_499, 1024u)).SampleLevel(_12, uv, 0.0f).x;
    float3 hdr_rgb = heap_tex2d(table_slot(_499, 1216u)).Sample(_13, uv).xyz;
    uint _776 = table_slot(_499, 128u);
    Texture2D<float4> tex_776_grad = heap_tex2d(_776);
    float3 _780 = tex_776_grad.Load(int3(2, 0, 0)).xyz;
    float3 _974 = tex_776_grad.Load(int3(3, 0, 0)).xyz;

    // Linear depth _748
    float2 _647_zw = CB4(0).zw;
    float _33 = 1.0f / ((_647_zw.y + 1.0f) - depth_raw);
    float _748 = ((_647_zw.x == 0.0f) || (_33 == 0.0f)) ? 0.0f : (_647_zw.x * _33);

    // --- Y-gradient (loads ONLY Y-gradient rows, folds into hdr_rgb immediately to cut peak live regs) ---
    float _769 = CB1_X(800);
    float4 _665 = CB4(656);
    float4 _685 = CB4(672);
    float4 _705 = CB4(688);
    float4 _725 = CB4(704);
    float4 _620 = CB4(784);
    float4 _838 = CB4(720);

    float _744 = saturate(saturate(_725.x * saturate(uv.y - _685.w)) - _705.w);
    float _789 = saturate(_665.w + saturate(_725.y * uv.y));

    float3 y_lo = max(_769, mad(_725.z, _780.x, _665.xyz));
    float3 y_md = max(_769, mad(_725.w, _780.y, _685.xyz));
    float3 y_hi = max(_769, mad(_838.x, _780.z, _705.xyz));

    float3 y_mid = mad(_620.z, mad(y_hi + y_lo, 0.5f, -y_md), y_md);
    float3 y_a = mad(y_mid - y_lo, _789, y_lo);
    float3 y_b = mad(y_hi - y_mid, _744, y_mid);
    float3 col_y = mad(y_b - y_a, uv.y, y_a) * hdr_rgb;

    // --- X-gradient (all Y-gradient constants _665/_685/_705/_725/_780 are now dead!) ---
    float4 _858 = CB4(736);
    float4 _878 = CB4(752);
    float4 _898 = CB4(768);

    float _972 = saturate(saturate(_898.y * saturate(uv.x - _878.x)) - _898.x);
    float _983 = saturate(_858.x + saturate(_898.z * uv.x));

    float3 x_lo = max(_769, mad(_898.w, _974.x, _838.yzw));
    float3 x_md = max(_769, mad(_620.x, _974.y, _858.yzw));
    float3 x_hi = max(_769, mad(_620.y, _974.z, _878.yzw));

    float3 x_mid = mad(_620.w, mad(x_hi + x_lo, 0.5f, -x_md), x_md);
    float3 x_a = mad(x_mid - x_lo, _983, x_lo);
    float3 x_b = mad(x_hi - x_mid, _972, x_mid);
    float3 col_xy = col_y * mad(x_b - x_a, uv.x, x_a);

    // --- Vignette falloff (row 0x260) ---
    float4 _2181 = CB4(608);
    float _2185 = _2181.w;
    float _1336_f = 0.0f;
    if (asuint(_2185) != 0u)
    {
        float4 _1228 = CB4(592);
        float4 _1248 = CB4(624);
        float4 _1262 = CB4(640);
        float _78 = uv.x - _1228.x;
        float _79 = uv.y - _1228.y;
        float _1277 = _1228.w * mad(_1248.w, _79, _1248.z * _78);
        float _1281 = _1228.z * mad(_1248.y, _79, _1248.x * _78);
        float _1293 = max_zero(_1262.w * mad(_1281, _1281, mad(_1277, _1277, -_1262.x)));
        float _1330;
        if (1.0f > _1293)
        {
            _1330 = 1.0f - exp2(-10.0f * _1293);
        }
        else
        {
            float _89 = _1293 - 1.0f;
            _1330 = 0.9980499744415283203125f + ((0.0f < _89) ? exp2(10.0f * (_1293 - 2.0f)) : 0.0f);
        }
        _1336_f = _2185 * _1330;
    }

    float2 _1094 = CB4(80).xy;
    float3 c_1370 = col_xy;
    if (asuint(_1094.x) != 0u)
    {
        float _1356 = saturate(mad(saturate(_1336_f), _1094.y, _1094.x));
        float3 _1359 = heap_tex2d(table_slot(_499, 1152u)).Sample(_13, uv).xyz;
        c_1370 = mad(_1359 - col_xy, _1356, col_xy);
    }

    // Exposure scale from A +0x80
    uint _1377 = _9.Load(((_515 + 128u) >> 5u) << 2u);
    float _1392 = asfloat(heap_bab(min(_1377, NULL_SLOT)).Load(_10.Load(min(_1377, 2097151u) << 2u)));
    float3 c_1400 = _1392 * c_1370;
    float _1412 = mad(0.07209999859333038330078125f, c_1400.z, mad(0.2125000059604644775390625f, c_1400.x, 0.7153999805450439453125f * c_1400.y));
    float2 _3830 = CB4(1120).xy;
    float _3881 = saturate(mad(0.039999999105930328369140625f / (0.039999999105930328369140625f + _1412), _3830.x, _3830.y));

    // --- Auto-exposure / adaptation blend (merged single `if (_738)`!) ---
    bool _738 = cb0_rows[s0 + 65u].x != 0u;
    float _1459;
    float _1504;
    if (_738)
    {
        float2 b0 = heap_buf(table_slot(_499, 0u)).Load(0u).xy;
        _1459 = saturate(b0.x);
        _1504 = saturate(b0.y);
    }
    else
    {
        float2 r3e0 = CB4(992).zw;
        _1459 = saturate(r3e0.x);
        _1504 = saturate(r3e0.y);
    }

    float _2153_f = tex_z;
    if ((asuint(_1504) | asuint(_1459)) != 0u)
    {
        float3 _1532 = heap_tex2d(table_slot(_499, 256u)).Sample(_13, uv).xyz;
        float2 _1558_yz = CB4(1072).yz;
        float3 s1532 = _1392 * _1532;
        float _1575 = mad(0.07209999859333038330078125f, s1532.z, mad(0.2125000059604644775390625f, s1532.x, 0.7153999805450439453125f * s1532.y));
        float _1590 = med3_fast(_1575, _1558_yz.x, _1558_yz.y);
        float4 _1860 = CB4(1056);

        float _1832_f;
        float _2108_f;
        if (_738)
        {
            float4 r400 = CB4(1024);
            // Denominator is bounded >= 1e-6f -> reciprocal is strictly finite (<= 1e6f), no 0*Inf possible.
            float _110 = 1.0f / max(9.9999999747524270787835121154785e-07f, _1590);
            float _1667_f = log2(r400.x * _110);
            float _122 = 1.0f / max(9.9999999747524270787835121154785e-07f, _1412);
            float _1987 = log2(r400.x * _122);

            if (asuint(r400.w) == 0u)
            {
                Texture1D<float4> tex_1c0 = heap_tex1d(table_slot(_499, 448u));
                float4 _1695 = CB4(1008);
                float inv_span = 1.0f / (_1695.y - _1695.x);

                float _114 = med3_fast(_1667_f, _1695.x, _1695.y) - _1695.x;
                float u1 = ((_114 == 0.0f) || (inv_span == 0.0f)) ? 0.0f : (_114 * inv_span);
                float _126 = med3_fast(_1987, _1695.x, _1695.y) - _1695.x;
                float u2 = ((_126 == 0.0f) || (inv_span == 0.0f)) ? 0.0f : (_126 * inv_span);

                float s1_lut = tex_1c0.SampleLevel(_13, u1, 0.0f).x;
                float s2_lut = tex_1c0.SampleLevel(_13, u2, 0.0f).x;
                _1832_f = mad(r400.y, med3_fast(s1_lut, _1695.z, _1695.w), _1667_f);
                _2108_f = mad(r400.y, med3_fast(s2_lut, _1695.z, _1695.w), _1987);
            }
            else
            {
                float off = r400.y * r400.z;
                _1832_f = off + _1667_f;
                _2108_f = off + _1987;
            }
        }
        else
        {
            float4 r380 = CB4(896);
            float r390 = CB1_X(912);
            float _1631 = log2(r380.w + _1590);
            float _108 = r380.z + mad(r390, _1590, -10.0f);
            _1832_f = mad(r380.y, 0.693147182464599609375f * _1631, _108);

            float _1951 = log2(r380.w + _1412);
            float _121 = r380.z + mad(r390, _1412, -10.0f);
            _2108_f = mad(r380.y, 0.693147182464599609375f * _1951, _121);
        }

        float _1886 = med3_fast(_1832_f, _1860.x, _1860.y);
        float _117 = _1860.z + mad(_1860.w * abs(_1886), sign_exact(_1886), _1886);
        float _1912 = mad(_1459, med3_fast(_117, _1860.x, _1860.y) - tex_1, tex_1);

        float _2119 = med3_fast(_2108_f, _1860.x, _1860.y);
        float _129 = _1860.z + mad(_1860.w * abs(_2119), sign_exact(_2119), _2119);
        _2153_f = exp2(mad(_1504, med3_fast(_129, _1860.x, _1860.y) - _1912, _1912));
    }

    // Apply vignette tint (row 0x260)
    float3 c_2335 = c_1400;
    if (asuint(_2185) != 0u)
    {
        c_2335 = mad(mad(_2181.xyz, c_1400, -c_1400), _1336_f, c_1400);
    }

    // Load primary blue-noise sample (x, y, layer) ONCE (saves 1 TEX load; only 1 scalar bn_xy kept live!).
    uint _2561 = _9.Load(((_515 + 192u) >> 5u) << 2u);
    uint _2673 = heap_bab(min(_2561, NULL_SLOT)).Load(1520u + _10.Load(min(_2561, 2097151u) << 2u)) & 31u;
    uint _2680 = table_slot(_515, 672u);
    uint bx = 63u & uint(frag_xy.x);
    uint by = 63u & uint(frag_xy.y);
    float bn_xy = mad(heap_tex2darr(_2680).Load(int4(bx, by, _2673, 0)).x, 2.0f, -1.0f);

    bool _565 = cb0_rows[s0 + 81u].y != 0u;
    float3 c_3412;
    if (_565)
    {
        // Issue Bloom UV + fetch FIRST so Bloom (B+0x4e0) overlaps with Bilateral Grid 3D (_2532) + Local Luma (_2537)!
        float2 _2604 = CB4(64).xy;
        float2 bloom_uv = uv;
        if (_2604.y != 0.0f)
        {
            // Direct Root CBV `cb130, space1` (Table B +0x520, row s2 + 4 = byte 64)
            float2 _2670 = asfloat(cb2_rows[s2 + 4u].xy);
            float bn_yx = mad(heap_tex2darr(_2680).Load(int4(by, bx, _2673, 0)).x, 2.0f, -1.0f);
            bloom_uv = mad(_2670 * _2604.y, float2(bn_xy, bn_yx), uv);
        }
        float3 _2707 = heap_tex2d(table_slot(_499, 1248u)).Sample(_14, bloom_uv).xyz;

        // Local exposure / bilateral grid (overlaps in flight with bloom!)
        float _2635 = 1.0f;
        float4 _2503 = CB4(960);
        if (asuint(_2503.x) != 0u)
        {
            float3 _2475 = heap_tex2d(_776).Load(int3(4, 0, 0)).xyz;
            float _2515 = log2(tex_z);
            float _2516 = log2(9.9999999392252902907785028219223e-09f + _1412);
            float _2517 = log2(9.9999999392252902907785028219223e-09f + _2475.y);
            float _162 = log2(9.9999999392252902907785028219223e-09f + _2475.z) - _2517;
            float _163 = _2516 - _2517;
            float _164 = _2515 + _2516;
            float _166 = 1.0f / max(9.9999999392252902907785028219223e-09f, _162);
            // Keep .Sample(_13, ...) matching console `image_sample` & v3.12!
            float2 _2532 = heap_tex3d(table_slot(_499, 1184u)).Sample(_13, float3(uv, mad(0.96875f * _163, _166, 0.015625f))).xy;
            float _2538 = heap_tex2d(table_slot(_499, 928u)).Sample(_13, uv).x;
            float _167 = 1.0f / _2532.y;
            // In the `false` branch `_2532.y >= 0.001f`, so `_167 <= 1000.0f` is strictly finite.
            float _2547 = (0.001000000047497451305389404296875f > _2532.y) ? _2538 : (_2532.x * _167);
            float _2548 = mad(CB1_X(976), _2538 - _2547, _2547 + _2515);
            float _172 = 2.4739310741424560546875f + _2548;
            _2635 = exp2(mad((0.0f < _172) ? _2503.z : _2503.y, _172, mad(_2503.w, _164 - _2548, -2.4739310741424560546875f - _164)));
        }

        float3 c_hdr = mad(_2604.x, _1392 * _2707, _2635 * c_2335) * tex_z;
        float3 c_2820 = float3(max_zero(c_hdr.x), max_zero(c_hdr.y), max_zero(c_hdr.z));

        float3 r520 = CB4(1312).xyz;
        if (asuint(r520.y) != 0u)
        {
            float _2774 = CB1_W(1308);
            float _2780 = r520.x;
            float _185 = 1.0f / _2780;
            bool _2782 = _185 == 0.0f;
            float3 l_rgb = float3(
                log2(((c_2820.x == 0.0f) || _2782) ? 0.0f : (c_2820.x * _185)),
                log2(((c_2820.y == 0.0f) || _2782) ? 0.0f : (c_2820.y * _185)),
                log2(((c_2820.z == 0.0f) || _2782) ? 0.0f : (c_2820.z * _185))
            );
            bool _2794 = _2774 == 0.0f;
            c_2820 = _2780 * float3(
                exp2((_2794 || (l_rgb.x == 0.0f)) ? 0.0f : (_2774 * l_rgb.x)),
                exp2((_2794 || (l_rgb.y == 0.0f)) ? 0.0f : (_2774 * l_rgb.y)),
                exp2((_2794 || (l_rgb.z == 0.0f)) ? 0.0f : (_2774 * l_rgb.z))
            );
        }

        // Flattened 1D LUT spline with local handle reuse
        float3 r500 = CB4(1280).xyz;
        float3 c_3087 = c_2820;
        if (asuint(r500.x) != 0u)
        {
            float4 _2854 = CB4(1328);
            float2 r540 = CB4(1344).xy;
            Texture1D<float4> tex_2c0 = heap_tex1d(table_slot(_499, 704u));
            c_3087.x = eval_lut1d_spline(c_2820.x, _2854, r540, r500.y, r500.z, tex_2c0);
            c_3087.y = eval_lut1d_spline(c_2820.y, _2854, r540, r500.y, r500.z, tex_2c0);
            c_3087.z = eval_lut1d_spline(c_2820.z, _2854, r540, r500.y, r500.z, tex_2c0);
        }

        // 3D LUT #1 (B +0x240)
        float3 lut1_uv = mad(0.069264076650142669677734375f, log2(c_3087 + 0.00310505204834043979644775390625f), 0.5922052860260009765625f);
        float3 c_3132 = heap_tex3d(table_slot(_499, 576u)).SampleLevel(_13, lut1_uv, 0.0f).xyz;

        // Optional depth-blended 3D LUTs #2/#3 (B +0x60 — warp-uniform params hoisted after gradient .Sample!)
        uint _3100 = _9.Load(((_499 + 96u) >> 5u) << 2u);
        uint _3207 = _10.Load(min(_3100, 2097151u) << 2u);
        ByteAddressBuffer bab_3101 = heap_bab(min(_3100, NULL_SLOT));
        float3 c_3358 = c_3132;
        if (int(bab_3101.Load(_3207)) >= 1)
        {
            float3 _3189 = heap_tex3d(table_slot(_499, 768u)).SampleLevel(_13, mad(0.96969699859619140625f, c_3132, 0.01515151560306549072265625f), 0.0f).xyz;
            // Issue _3316 2D mask fetch right alongside _3189 3D LUT!
            float3 _3316 = heap_tex2d(table_slot(_499, 1120u)).Sample(_13, uv).xyz;
            float4 b_a = WaveReadLaneFirst(asfloat(bab_3101.Load4(16u + _3207)));
            float b_32 = WaveReadLaneFirst(asfloat(bab_3101.Load(32u + _3207)));
            float _3304 = saturate(((b_a.z > _748) ? saturate((_748 - b_a.x) * b_a.y) : saturate(mad(-b_a.w, _748 - b_a.z, 1.0f))) + b_32);
            float3 c_3312 = mad(_3189 - c_3132, _3304, c_3132);

            float3 _3331 = heap_tex3d(table_slot(_499, 192u)).SampleLevel(_13, mad(0.96969699859619140625f, c_3312, 0.01515151560306549072265625f), 0.0f).xyz;
            float3 b_b = WaveReadLaneFirst(asfloat(bab_3101.Load3(36u + _3207)));
            float2 b_c = WaveReadLaneFirst(asfloat(bab_3101.Load2(48u + _3207)));
            float _3337 = saturate(((b_b.z > _748) ? saturate((_748 - b_b.x) * b_b.y) : saturate(mad(-b_c.x, _748 - b_b.z, 1.0f))) + b_c.y);
            float _3341 = mad(0.072200000286102294921875f, _3316.z, mad(0.2125999927520751953125f, _3316.x, 0.715200006961822509765625f * _3316.y));
            c_3358 = mad(_3331 - c_3312, _3337 * _3341, c_3312);
        }

        // Final 3D ODT LUT (B +0x3e0)
        float _231 = 1.0f / r520.z;
        float _235 = r520.z - 1.0f;
        bool _3372 = _231 == 0.0f;
        float _3374 = ((_235 == 0.0f) || _3372) ? 0.0f : (_235 * _231);
        float _3376 = _3372 ? 0.0f : (0.5f * _231);
        float3 odt_in = 14.0f * (c_3358 - 0.4183773100376129150390625f);
        float3 odt_uv = mad(_3374, mad(0.071428574621677398681640625f, log2(mad(0.180000007152557373046875f, exp2(odt_in), 1.0000000116860974230803549289703e-07f)), 0.59508669376373291015625f), _3376);
        c_3412 = heap_tex3d(table_slot(_499, 992u)).SampleLevel(_13, odt_uv, 0.0f).xyz;
    }
    else
    {
        uint _2345 = table_slot(_499, 32u);
        Buffer<float4> buf_2345 = heap_buf(_2345);
        float3 _2349 = WaveReadLaneFirst(buf_2345.Load(0u).xyz);
        float4 _2371 = WaveReadLaneFirst(buf_2345.Load(1u));
        float3 s = c_2335 * _2153_f;
        float3 m = float3(max_zero(s.x), max_zero(s.y), max_zero(s.z));
        float3 inv_d = 1.0f / mad(mad(m, _2349.x, _2349.y), m, _2371.z);
        float3 num = mad(mad(mad(m, _2349.x, _2371.x), m, _2371.y), inv_d, -_2371.w);
        c_3412 = saturate(num * _2349.z);
    }

    // --- Second vignette / screen fade (row 0x220) ---
    float4 _3442 = CB4(544);
    float3 c_3690 = c_3412;
    if (asuint(_3442.w) != 0u)
    {
        float4 _3482 = CB4(528);
        float4 _3502 = CB4(560);
        float4 _3519 = CB4(576);
        float _238 = uv.x - _3482.x;
        float _239 = uv.y - _3482.y;
        float _3547 = _3482.w * mad(_3502.w, _239, _3502.z * _238);
        float _3551 = _3482.z * mad(_3502.y, _239, _3502.x * _238);
        float _3553 = mad(_3551, _3551, mad(_3547, _3547, -_3519.x));
        float _3561 = heap_tex1d(table_slot(_499, 160u)).Sample(_13, saturate(_3553 * _3519.w)).w;
        float _3567 = _3442.w * _3561;
        bool _3563 = _3519.z > 1.0f;
        float3 c_in = c_3412;
        if (_3563)
        {
            float3 inv_s = 1.0f / (_3519.z + c_3412);
            c_in = float3(
                ((c_3412.x == 0.0f) || (inv_s.x == 0.0f)) ? 0.0f : (c_3412.x * inv_s.x),
                ((c_3412.y == 0.0f) || (inv_s.y == 0.0f)) ? 0.0f : (c_3412.y * inv_s.y),
                ((c_3412.z == 0.0f) || (inv_s.z == 0.0f)) ? 0.0f : (c_3412.z * inv_s.z)
            );
        }
        float3 target_c = _3563 ? clamp(_3442.xyz, 0.0f, 0.5f) : _3442.xyz;
        float3 c_bl = mad(target_c - c_in, _3567, c_in);
        if (_3563)
        {
            float3 num = _3519.z * c_bl;
            // Denominator is bounded >= 1e-6f -> reciprocal is strictly finite (<= 1e6f).
            float3 inv_1 = 1.0f / max(9.9999999747524270787835121154785e-07f, 1.0f - c_bl);
            c_3690 = num * inv_1;
        }
        else
        {
            c_3690 = c_bl;
        }
    }

    // Direct Root CBV `cb129, space1` (Table B +0x500): row s1+2 .w = _3720, row s1+3 .xyz = _3733
    float3 c_3781 = c_3690;
    if (!_565)
    {
        float _3720 = asfloat(cb1_rows[s1 + 2u].w);
        float3 _3733 = asfloat(cb1_rows[s1 + 3u].xyz);
        float3 lg = log2(c_3690);
        bool _3749 = _3733.x == 0.0f;
        c_3781 = float3(
            (0.003130800090730190277099609375f > c_3690.x) ? (_3720 * c_3690.x) : mad(exp2((_3749 || (lg.x == 0.0f)) ? 0.0f : (_3733.x * lg.x)), _3733.y, -_3733.z),
            (0.003130800090730190277099609375f > c_3690.y) ? (_3720 * c_3690.y) : mad(exp2((_3749 || (lg.y == 0.0f)) ? 0.0f : (_3733.x * lg.y)), _3733.y, -_3733.z),
            (0.003130800090730190277099609375f > c_3690.z) ? (_3720 * c_3690.z) : mad(exp2((_3749 || (lg.z == 0.0f)) ? 0.0f : (_3733.x * lg.z)), _3733.y, -_3733.z)
        );
    }

    // Night-vision / scotopic desaturation tint
    float4 _3816 = CB4(1104);
    float4 _3852 = CB4(1152);
    float _3859 = mad(0.1606999933719635009765625f, c_3781.z, mad(0.324400007724761962890625f, c_3781.y, 0.514900028705596923828125f * c_3781.x));
    float _3861 = mad(0.06419999897480010986328125f, c_3781.z, mad(0.67040002346038818359375f, c_3781.y, 0.265399992465972900390625f * c_3781.x));
    float _3863 = mad(0.85039997100830078125f, c_3781.z, mad(0.1247999966144561767578125f, c_3781.y, 0.02480000071227550506591796875f * c_3781.x));
    float _3875 = max_zero(_3861);
    float _3884 = mad(mad(max_zero(_3863) + _3875, 1.0f / max(0.00999999977648258209228515625f, _3859), 1.0f), 1.33000004291534423828125f, -1.67999994754791259765625f);
    float _3892 = _3816.w * (_3884 * _3875);
    float3 c_3896 = mad(mad(_3892, _3816.xyz, -c_3781), _3881, c_3781);

    // Optional overlay / lens distortion texture (B +0x420)
    float3 c_3972 = c_3896;
    if (asuint(_3852.w) != 0u)
    {
        float4 _3932 = CB4(1168);
        float _294 = 1.0f / mad(_3932.y - _3932.x, uv.x, _3932.x);
        float _297 = 1.0f / mad(_3932.z - _3932.w, uv.y, _3932.w);
        float2 ov_uv = float2(
            mad(_3852.z * (uv.x - 0.5f), _297, 0.5f - _3852.x),
            mad(_3852.z * (uv.y - 0.5f), _294, 0.5f - _3852.y)
        );
        float3 _3962 = heap_tex2d(table_slot(_499, 1056u)).Sample(_13, ov_uv).xyz;
        c_3972 = mad(_3852.w, _3962 - c_3896, c_3896);
    }

    // Final luma (alpha) + blue-noise dither (reuses bn_xy!; cb129 row s1 .w = byte 12)
    float3 _4053 = CB4(384).xyz;
    float _4074 = mad(0.07209999859333038330078125f, c_3972.z, mad(0.2125000059604644775390625f, c_3972.x, 0.7153999805450439453125f * c_3972.y));
    bool _4076 = cb1_rows[s1].w == 0u;
    float _4097 = _4076 ? bn_xy : ((1.0f - sqrt(1.0f - abs(bn_xy))) * sign_exact(bn_xy));
    float3 c_out = mad(_4053, _4097, c_3972);

    SPIRV_Cross_Output stage_output;
    if (_4076)
        stage_output.SV_Target = saturate(float4(c_out, _4074));
    else
        stage_output.SV_Target = float4(c_out, _4074);
    return stage_output;
}
