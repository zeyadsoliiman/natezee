// 0908c3a85098c08c, compute: 3D Cloud Coverage Bake (4x4x4, Direct Root CBV cb128).
// Bit-exact (0-ULP) specialization of the stock 4-channel 5-tap diagonal cloud coverage filter:
//   - Stock outer loop (c = 0..3) redundantly sampled BOTH tex_map and tex_hi plus ALL 4 LUT
//     channels at every diagonal tap and discarded 3 of the 4 channels (up to 112 texture fetches
//     per voxel, plus @code index loads and a 4096-iter trip guard).
//   - This rewrite unrolls and specializes each channel so:
//       * ch0 samples ONLY tex_map.xy + ch0 LUT (skips tex_hi and ch1/ch2/ch3 LUTs);
//       * ch1 samples ONLY tex_map.z  + ch1 LUT (and shares tex_map taps with ch0 when r1 == r0);
//       * ch2 samples ONLY tex_map.w  + ch2 LUT when z < 0.5, and executes 0 taps when z >= 0.5;
//       * ch3 samples ONLY tex_hi.x   + ch3 LUT when z >= 0.5, and executes 0 taps when z < 0.5;
//       * Center tap also skips tex_hi when z < 0.5.
//   - Preserves exact sequential left-to-right float accumulation order and 0-ULP NaN/zero semantics.

#include "view_heap_layout.hlsli"

// ud[1].x = Table 0, ud[1].y = Table 1, ud[1].z = USER_DIRECT_SHIFTS (nibble 0 = cb128 row shift).
cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
cbuffer DirectCb0 : register(b128, space1) { uint4 cb0_rows[4096]; };

ByteAddressBuffer table_lists : register(t252, space1);

SamplerState samp0 : register(s0, space0);
SamplerState samp1 : register(s1, space0);

Texture2D<float4> heap_tex2d(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[min(i, NULL_SLOT)]; return r; }
RWTexture3D<float4> heap_rwtex3d(uint i) { RWTexture3D<float4> r = ResourceDescriptorHeap[min(i, NULL_SLOT)]; return r; }

uint table_slot(uint base, uint off_bytes)
{
    return table_lists.Load(((base + off_bytes) >> 5u) << 2u);
}

float eval_ch0(Texture2D<float4> tex_lut, float2 raw_xy, float z_norm)
{
    float a = saturate(raw_xy.x);
    float b = saturate(raw_xy.y);
    if (a > 0.0f || b > 0.0f)
    {
        float s0 = tex_lut.SampleLevel(samp1, float2(a, z_norm), 0.0f).x;
        float s1 = tex_lut.SampleLevel(samp1, float2(b, z_norm), 0.0f).y;
        return max(s0, s1);
    }
    return 0.0f;
}

float eval_ch1(Texture2D<float4> tex_lut, float raw_z, float z_norm)
{
    float c = saturate(raw_z);
    return (c > 0.0f) ? tex_lut.SampleLevel(samp1, float2(c, z_norm), 0.0f).z : 0.0f;
}

float eval_ch23(Texture2D<float4> tex_lut, float raw_v, float z_norm)
{
    float d = saturate(raw_v);
    return (d > 0.0f) ? tex_lut.SampleLevel(samp1, float2(d, z_norm), 0.0f).w : 0.0f;
}

float finish_avg(precise float c, precise float v0, precise float v1, precise float v2, precise float v3)
{
    precise float s = ((((c + v0) + v1) + v2) + v3);
    return (s == 0.0f) ? 0.0f : (asfloat(0x3E4CCCCDu) * s);
}

[numthreads(4, 4, 4)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint3 coord = (gid << 2u) + gtid;
    uint t0 = ud[1].x;
    uint t1 = ud[1].y;
    uint s0 = ud[1].z & 15u;

    uint4 r142 = cb0_rows[s0 + 142u];
    float2 uv_off = asfloat(cb0_rows[s0 + 177u].zw);

    float inv_w = 1.0f / float(r142.y);
    float inv_h = 1.0f / float(r142.z);
    float inv_d = 1.0f / float(r142.w);

    float fx = float(coord.x) + 0.5f;
    float fy = float(coord.y) + 0.5f;
    float fz = float(coord.z) + 0.5f;

    float x_norm = (inv_w == 0.0f) ? 0.0f : (fx * inv_w);
    float y_norm = (inv_h == 0.0f) ? 0.0f : (fy * inv_h);
    float z_norm = (inv_d == 0.0f) ? 0.0f : (fz * inv_d);

    float u0 = mad(uv_off.x, z_norm, x_norm);
    float v0 = mad(uv_off.y, z_norm, y_norm);

    Texture2D<float4> tex_map = heap_tex2d(table_slot(t0, 2176u));
    Texture2D<float4> tex_lut = heap_tex2d(table_slot(t0, 1984u));

    bool low_z = (0.5f > z_norm);

    // Center tap (tex_hi is only fetched when !low_z)
    float4 c_map = tex_map.SampleLevel(samp0, float2(u0, v0), 0.0f);
    float ch0 = eval_ch0(tex_lut, c_map.xy, z_norm);
    float ch1 = eval_ch1(tex_lut, c_map.z, z_norm);
    float ch2 = 0.0f;
    float ch3 = 0.0f;
    if (low_z)
    {
        ch2 = eval_ch23(tex_lut, c_map.w, z_norm);
    }
    else
    {
        Texture2D<float4> tex_hi = heap_tex2d(table_slot(t0, 1888u));
        float c_hi = tex_hi.SampleLevel(samp0, float2(u0, v0), 0.0f).x;
        ch3 = eval_ch23(tex_lut, c_hi, z_norm);
    }

    float r0 = asfloat(cb0_rows[s0 + 188u].y);
    float r1 = asfloat(cb0_rows[s0 + 195u].y);
    float r2 = asfloat(cb0_rows[s0 + 202u].y);
    float r3 = asfloat(cb0_rows[s0 + 209u].y);

    bool do0 = !(0.0f >= r0);
    bool do1 = !(0.0f >= r1);
    bool do2 = !(0.0f >= r2) && low_z;
    bool do3 = !(0.0f >= r3) && !low_z;

    // Channel 0 (and share tex_map taps with ch1 / ch2 whenever radii match — wave-uniform branch!)
    bool share1 = do0 && do1 && (r1 == r0);
    bool share2 = do0 && do2 && (r2 == r0);
    if (do0)
    {
        float rp = r0;
        float rn = -r0;
        float up = mad(rp, inv_w, u0);
        float un = mad(rn, inv_w, u0);
        float vp = mad(rp, inv_h, v0);
        float vn = mad(rn, inv_h, v0);

        float4 s_pp = tex_map.SampleLevel(samp0, float2(up, vp), 0.0f);
        float4 s_np = tex_map.SampleLevel(samp0, float2(un, vp), 0.0f);
        float4 s_nn = tex_map.SampleLevel(samp0, float2(un, vn), 0.0f);
        float4 s_pn = tex_map.SampleLevel(samp0, float2(up, vn), 0.0f);

        ch0 = finish_avg(
            ch0,
            eval_ch0(tex_lut, s_pp.xy, z_norm),
            eval_ch0(tex_lut, s_np.xy, z_norm),
            eval_ch0(tex_lut, s_nn.xy, z_norm),
            eval_ch0(tex_lut, s_pn.xy, z_norm)
        );
        if (share1)
        {
            ch1 = finish_avg(
                ch1,
                eval_ch1(tex_lut, s_pp.z, z_norm),
                eval_ch1(tex_lut, s_np.z, z_norm),
                eval_ch1(tex_lut, s_nn.z, z_norm),
                eval_ch1(tex_lut, s_pn.z, z_norm)
            );
        }
        if (share2)
        {
            ch2 = finish_avg(
                ch2,
                eval_ch23(tex_lut, s_pp.w, z_norm),
                eval_ch23(tex_lut, s_np.w, z_norm),
                eval_ch23(tex_lut, s_nn.w, z_norm),
                eval_ch23(tex_lut, s_pn.w, z_norm)
            );
        }
    }

    // Channel 1 (if not shared with ch0; can also share tex_map taps with ch2 when r2 == r1)
    bool share2_with_1 = do1 && !share1 && do2 && !share2 && (r2 == r1);
    if (do1 && !share1)
    {
        float rp = r1;
        float rn = -r1;
        float up = mad(rp, inv_w, u0);
        float un = mad(rn, inv_w, u0);
        float vp = mad(rp, inv_h, v0);
        float vn = mad(rn, inv_h, v0);

        float4 s_pp = tex_map.SampleLevel(samp0, float2(up, vp), 0.0f);
        float4 s_np = tex_map.SampleLevel(samp0, float2(un, vp), 0.0f);
        float4 s_nn = tex_map.SampleLevel(samp0, float2(un, vn), 0.0f);
        float4 s_pn = tex_map.SampleLevel(samp0, float2(up, vn), 0.0f);

        ch1 = finish_avg(
            ch1,
            eval_ch1(tex_lut, s_pp.z, z_norm),
            eval_ch1(tex_lut, s_np.z, z_norm),
            eval_ch1(tex_lut, s_nn.z, z_norm),
            eval_ch1(tex_lut, s_pn.z, z_norm)
        );
        if (share2_with_1)
        {
            ch2 = finish_avg(
                ch2,
                eval_ch23(tex_lut, s_pp.w, z_norm),
                eval_ch23(tex_lut, s_np.w, z_norm),
                eval_ch23(tex_lut, s_nn.w, z_norm),
                eval_ch23(tex_lut, s_pn.w, z_norm)
            );
        }
    }

    // Channel 2 (only active when low_z; if !low_z, ch2 is exact 0.0f with 0 taps)
    if (do2 && !share2 && !share2_with_1)
    {
        float rp = r2;
        float rn = -r2;
        float up = mad(rp, inv_w, u0);
        float un = mad(rn, inv_w, u0);
        float vp = mad(rp, inv_h, v0);
        float vn = mad(rn, inv_h, v0);

        float s_pp = tex_map.SampleLevel(samp0, float2(up, vp), 0.0f).w;
        float s_np = tex_map.SampleLevel(samp0, float2(un, vp), 0.0f).w;
        float s_nn = tex_map.SampleLevel(samp0, float2(un, vn), 0.0f).w;
        float s_pn = tex_map.SampleLevel(samp0, float2(up, vn), 0.0f).w;

        ch2 = finish_avg(
            ch2,
            eval_ch23(tex_lut, s_pp, z_norm),
            eval_ch23(tex_lut, s_np, z_norm),
            eval_ch23(tex_lut, s_nn, z_norm),
            eval_ch23(tex_lut, s_pn, z_norm)
        );
    }

    // Channel 3 (only active when !low_z; if low_z, ch3 is exact 0.0f with 0 taps)
    if (do3)
    {
        Texture2D<float4> tex_hi = heap_tex2d(table_slot(t0, 1888u));
        float rp = r3;
        float rn = -r3;
        float up = mad(rp, inv_w, u0);
        float un = mad(rn, inv_w, u0);
        float vp = mad(rp, inv_h, v0);
        float vn = mad(rn, inv_h, v0);

        float s_pp = tex_hi.SampleLevel(samp0, float2(up, vp), 0.0f).x;
        float s_np = tex_hi.SampleLevel(samp0, float2(un, vp), 0.0f).x;
        float s_nn = tex_hi.SampleLevel(samp0, float2(un, vn), 0.0f).x;
        float s_pn = tex_hi.SampleLevel(samp0, float2(up, vn), 0.0f).x;

        ch3 = finish_avg(
            ch3,
            eval_ch23(tex_lut, s_pp, z_norm),
            eval_ch23(tex_lut, s_np, z_norm),
            eval_ch23(tex_lut, s_nn, z_norm),
            eval_ch23(tex_lut, s_pn, z_norm)
        );
    }

    RWTexture3D<float4> out_tex = heap_rwtex3d(table_slot(t1, 0u));
    out_tex[coord] = float4(ch0, ch1, ch2, ch3);
}
