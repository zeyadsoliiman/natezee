#include "view_heap_layout.hlsli"

// 7fb750dd116507fe, pixel: Clustered Deferred Local+IBL Lighting (No-Direct-Sun, Dual-Lobe Specular
// + Skin/SSS Back-Scatter + Clearcoat/Wetness + 9-Tap Blue-Noise Albedo Pre-Blur variant).
// Paired with Zero-GS TOPO(19) tiled-lighting vertex shaders (1d7b3021 / 25ebc920 / 72c739b6 / 23f70fe3).
//
// Interface (verified 1:1 against translated DXIL):
//   - b0, space0: UserData (20 dwords: ud2.x = table0, ud2.y = table1, ud4.x = USER_DIRECT_SHIFTS)
//   - b128, space1: Direct Root CBV t0 0x1620 (water + caustics)
//   - b129, space1: Direct Root CBV skin/coat params (+1, +2, +3)
//   - b130, space1: Direct Root CBV t1 0x0180 (camera world pos at +12)
//   - t252 (slot table), t253 (raw view shifts), space1
//   - Immediate samplers s0..s4, space0
//   - Input: SV_Position (xy); Outputs: SV_Target0 (float4), SV_Target1 (uint)
//
// Register-pressure & instruction optimizations vs translated DXIL (bit-exact):
//   1. Defers `eval_water_sigma` (4 tex samples) into Phase 2 ONLY for submerged lights (`l_fl24 & 0x40000`).
//   2. Defers 9-tap blue-noise albedo blur, `alb_lut` (0x0ba0), `eval_caustics`, and `sss_mat` split/mul
//      out of Phase 1 into Phase 3 (saves 12+ live VGPRs across the light loop).
//   3. Re-derives `refl_base`/`refl_s2`/`refl_coat` on demand inside Phase 2 & skips secondary lobe
//      reflection math when `s2_w == 0` and coat math when `coat_w == 0`.
//   4. Packs scalar pixel/material flags into a single `uint` bitfield across Phase 1 -> Phase 3.
//   5. Eliminates translator's synthetic `LOOP_LIMIT=128` `discard`, restoring clean Early-Z PSV.
//   6. Replaces ~160-inst software f32->f16 RTNE and software udiv with hardware `f32tof16` & uint div.

cbuffer RootCB : register(b0, space0) {
    uint4 ud0;
    uint4 ud1;
    uint4 ud2;
    uint4 ud3;
    uint4 ud4;
};

cbuffer DirectCB128 : register(b128, space1) { uint4 cb128[4096]; }; // t0 0x1620 (water + caustics)
cbuffer DirectCB129 : register(b129, space1) { uint4 cb129[4096]; }; // skin/coat params
cbuffer DirectCB130 : register(b130, space1) { uint4 cb130[4096]; }; // t1 0x0180 (camera world pos)

ByteAddressBuffer t_views  : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0); // clamp linear
SamplerState s1 : register(s1, space0); // clamp linear mip
SamplerState s2 : register(s2, space0); // wrap linear mip
SamplerState s3 : register(s3, space0); // border linear
SamplerState s4 : register(s4, space0); // clamp indirect

struct PSOut {
    float4 rt0 : SV_Target0;
    uint   rt1 : SV_Target1;
};

static const uint DL_MAX_BYTE     = 2147483584u;
static const uint DL_MAX_CB_BASE  = 2147418112u;
static const uint DL_MAX_BIAS_IDX = 2097151u;

static uint load_slot(uint byte_addr) {
    return t_views.Load((byte_addr >> 5u) << 2u);
}

static ByteAddressBuffer open_cbv(uint base, uint off, out uint shift) {
    uint word = load_slot(base + off);
    bool in_heap = (word >> 31u) != 0u;
    shift = min(in_heap ? (word << 4u) : 0u, DL_MAX_CB_BASE);
    return ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
}

static ByteAddressBuffer open_raw(uint base, uint off, out uint shift) {
    uint word = load_slot(base + off);
    bool in_heap = (word >> 31u) != 0u;
    uint sh = in_heap ? (word << 4u) : t_shifts.Load(min(word, DL_MAX_BIAS_IDX) << 2u);
    shift = min(sh, DL_MAX_CB_BASE);
    return ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
}

static uint raw_addr(uint shift, uint off) {
    return min(shift + off, DL_MAX_BYTE);
}

static Buffer<float4> open_tbuf_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture1D<float4> open_tex1d_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture2D<float4> open_tex2d_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture2D<uint4> open_tex2d_u(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture2DArray<float4> open_tex2da_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture3D<uint4> open_tex3d_u(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture2D<float4> open_bindless_2d(uint slot) {
    return ResourceDescriptorHeap[min(slot, TITLE_LIMIT)];
}

static TextureCube<float4> open_bindless_cube(uint slot) {
    return ResourceDescriptorHeap[min(slot, TITLE_LIMIT)];
}

static float mul_zs(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

static float rcp_pos_inf(float x) {
    float r = rcp(x);
    return isinf(r) ? abs(r) : r;
}

static uint f32_to_f16_rtne(float val) {
    uint bits = asuint(val);
    uint sign = (bits >> 16u) & 0x8000u;
    uint mag  = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) {
        return sign | 0x7e00u | ((mag >> 13u) & 0x3ffu);
    }
    if (mag >= 0x47800000u) {
        return sign | 0x7c00u;
    }
    uint exp_b = max(mag & 0x7f800000u, 0x38800000u);
    float scaled = round(asfloat(mag) * asfloat(0x84000000u - exp_b)) * asfloat(exp_b - 0x05000000u);
    return sign | (f32tof16(scaled) & 0xffffu);
}

static float3 decode_oct12(float3 enc) {
    uint b0 = (uint)(255.0f * enc.x);
    uint b1 = (uint)(255.0f * enc.y);
    uint b2 = (uint)(255.0f * enc.z);
    uint p01 = (b1 << 8u) | b0;
    uint p24 = (b2 << 16u) | p01;
    float ox = mad(asfloat(0x3a000801u), (float)(p01 & 0xfffu), -1.0f);
    float oy = mad(asfloat(0x3a000801u), (float)((p24 >> 12u) & 0xfffu), -1.0f);
    float oz = (1.0f - abs(ox)) - abs(oy);
    float t  = saturate(-oz);
    float nx = ox + ((ox >= 0.0f) ? -t : t);
    float ny = oy + ((oy >= 0.0f) ? -t : t);
    float inv_l = rsqrt(mad(oz, oz, mad(nx, nx, ny * ny)));
    return float3(mul_zs(nx, inv_l), mul_zs(ny, inv_l), mul_zs(oz, inv_l));
}

static float3 water_darken_fixed(float3 c) {
    float3 s = sqrt(c);
    float3 den = mad(asfloat(0xbea8f5c4u), s, asfloat(0x40151eb8u));
    float3 num = mad(asfloat(0x40151eb8u), s, asfloat(0xbea8f5c4u));
    float3 r = saturate(float3(mul_zs(num.x, rcp(den.x)), mul_zs(num.y, rcp(den.y)), mul_zs(num.z, rcp(den.z))));
    return r * r;
}

static float fast_acos(float x) {
    float ax = saturate(abs(x));
    float p = mad(asfloat(0xbb8edf71u), ax, asfloat(0x3c9f7a3du));
    p = mad(p, ax, asfloat(0xbd38da84u));
    p = mad(p, ax, asfloat(0x3db42b3cu));
    p = mad(p, ax, asfloat(0xbe5bae85u));
    p = mad(p, ax, asfloat(0x3fc90fdbu));
    float s = sqrt(saturate(1.0f - ax));
    return (x < 0.0f) ? mad(-p, s, asfloat(0x40490fdbu)) : (p * s);
}

static float3 eval_water_sigma(uint t0, uint sh128, uint sh130, float3 pos_cam) {
    float3 pos_w = pos_cam - asfloat(cb130[sh130 + 12u].xyz);

    float4 w_c0 = asfloat(cb128[sh128 + 115u]); // 0x730
    uint   w_fl = asuint(w_c0.w);
    float4 w_c1 = asfloat(cb128[sh128 + 116u]); // 0x740
    float3 abs_a = w_c0.xyz;
    float3 abs_b = w_c1.xyz;
    if ((w_fl & 8u) != 0u) {
        uint sh_wb;
        ByteAddressBuffer b_wb = open_cbv(t0, 0x1680u, sh_wb);
        float4 b0 = asfloat(b_wb.Load4(raw_addr(sh_wb, 0x00u)));
        float4 b1 = asfloat(b_wb.Load4(raw_addr(sh_wb, 0x10u)));
        float2 uv_lo = float2((pos_w.x - b1.x) * rcp(b1.z), mad(-(pos_w.y - b1.y), rcp(b1.w), 1.0f));
        float2 uv_hi = float2((pos_w.x - b0.x) * rcp(b0.z), mad(-(pos_w.y - b0.y), rcp(b0.w), 1.0f));
        float4 s_e80 = open_tex2d_f(t0, 0x0e80u).SampleLevel(s0, uv_lo, 0.0f);
        float4 s_860 = open_tex2d_f(t0, 0x0860u).SampleLevel(s0, uv_hi, 0.0f);
        float4 s_138 = open_tex2d_f(t0, 0x1380u).SampleLevel(s0, uv_lo, 0.0f);
        float4 s_6e0 = open_tex2d_f(t0, 0x06e0u).SampleLevel(s0, uv_hi, 0.0f);
        float2 half_s = 0.5f * b1.zw;
        float2 d_box = saturate(abs((pos_w.xy - half_s) - b1.xy) * rcp(half_s));
        float ed = saturate(asfloat(0x40a00001u) * (max(d_box.x, d_box.y) + asfloat(0xbf4ccccdu)));
        float sm = (ed * ed) * mad(-2.0f, ed, 3.0f);
        float4 m_a = mad(sm, s_860 - s_e80, s_e80);
        float4 m_b = mad(sm, s_6e0 - s_138, s_138);
        abs_a = m_a.xyz * m_a.w;
        abs_b = m_b.xyz * m_b.w;
    }
    if ((w_fl & 40u) == 40u) {
        abs_a *= w_c0.xyz;
        abs_b *= w_c1.xyz;
    }
    if ((w_fl & 16u) != 0u) {
        float4 o0 = asfloat(cb128[sh128 + 112u]); // 0x700
        float4 o1 = asfloat(cb128[sh128 + 113u]); // 0x710
        abs_a = mad(o0.w, o0.xyz - abs_a, abs_a);
        abs_b = mad(o0.w, o1.xyz - abs_b, abs_b);
    }
    return max(abs_b, abs_a);
}

static float2 eval_caustics(
    uint t0, uint sh128,
    float2 screen_dims, float2 pzw, float2 px_f,
    uint px_u, uint py_u,
    float lin_d, float3 n_base, float3 pos_w,
    uint4 g_raw, float4 m_a, float4 m_b, float2 c_scales)
{
    Texture2D<float4> tex_d = open_tex2d_f(t0, 0x0dc0u);
    uint max_x = (uint)(screen_dims.x - 1.0f);
    uint max_y = (uint)(screen_dims.y - 1.0f);
    uint bx0 = px_u & ~1u;
    uint by0 = py_u & ~1u;
    uint bx1 = min(max_x, bx0 + 2u);
    uint by1 = min(max_y, by0 + 2u);
    bx0 = min(max_x, bx0);
    by0 = min(max_y, by0);

    float d11 = tex_d.Load(int3(bx1, by1, 0)).x;
    float d00 = tex_d.Load(int3(bx0, by0, 0)).x;
    float d01 = tex_d.Load(int3(bx0, by1, 0)).x;
    float d10 = tex_d.Load(int3(bx1, by0, 0)).x;

    float pdiff = pzw.y - pzw.x;
    float pprod = pzw.y * pzw.x;
    float thresh = 0.125f * max(asfloat(0x3727c5acu), lin_d);
    float fx = frac(0.5f * px_f.x);
    float fy = frac(0.5f * px_f.y);
    float omx = 1.0f - fx;
    float omy = 1.0f - fy;

    float ld11 = abs(mad(pprod, rcp(mad(pdiff, d11, pzw.x)), -lin_d));
    float ld00 = abs(mad(pprod, rcp(mad(pdiff, d00, pzw.x)), -lin_d));
    float ld01 = abs(mad(pprod, rcp(mad(pdiff, d01, pzw.x)), -lin_d));
    float ld10 = abs(mad(pprod, rcp(mad(pdiff, d10, pzw.x)), -lin_d));

    float w11 = (ld11 < thresh) ? (fy * fx)   : 0.0f;
    float w00 = (ld00 < thresh) ? (omy * omx) : 0.0f;
    float w01 = (ld01 < thresh) ? (omx * fy)  : 0.0f;
    float w10 = (ld10 < thresh) ? (omy * fx)  : 0.0f;

    float4 q = saturate(asfloat(0x3c820821u) * float4((float)(g_raw.x & 63u), (float)(g_raw.y & 63u), (float)(g_raw.z & 63u), (float)(g_raw.w & 63u)));
    float inv_w = rcp((w01 + w11) + (w10 + w00));
    float q_acc = q.y * w11 + q.x * w01 + q.w * w00 + q.z * w10;
    float a_acc = m_a.y * w11 + m_a.x * w01 + m_a.w * w00 + m_a.z * w10;
    float b_acc = m_b.y * w11 + m_b.x * w01 + m_b.w * w00 + m_b.z * w10;

    float depth_c = saturate(mul_zs(q_acc, inv_w));
    float om_dc   = saturate(mad(-q_acc, inv_w, 1.0f));
    float ca_a    = saturate(mul_zs(a_acc, inv_w));
    float ca_b    = saturate(mul_zs(b_acc, inv_w));

    uint sh_t0_1640;
    ByteAddressBuffer b_t0_1640 = open_cbv(t0, 0x1640u, sh_t0_1640);
    float2 p1e4 = asfloat(b_t0_1640.Load2(raw_addr(sh_t0_1640, 0x1e4u)));
    float tmp = depth_c + 0.2f;
    float f_att = mad(rcp(tmp * tmp), asfloat(0x3d23d70au), asfloat(0xbcea4a8cu));
    float w_mix = mad(p1e4.y, f_att - om_dc, om_dc);
    float out_a = (c_scales.x * ca_a) * w_mix;
    float out_b = c_scales.y * (om_dc * ca_b);

    if (out_a > 0.0f || out_b > 0.0f) {
        uint sh_t0_300;
        ByteAddressBuffer b_t0_300 = open_raw(t0, 0x0300u, sh_t0_300);
        uint  f5f0 = b_t0_300.Load(raw_addr(sh_t0_300, 0x5f0u));
        float f608 = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x608u)));
        float s75c  = asfloat(cb128[sh128 + 117u].w);       // 0x75c
        float s764x = asfloat(cb128[sh128 + 118u].y);       // 0x764
        float s764z = asfloat(cb128[sh128 + 118u].w);       // 0x76c
        float sacc  = asfloat(cb128[sh128 + 172u].w);       // 0xacc

        float fk = asfloat(0x40b2d2d8u) * (float)(f5f0 & 63u);
        float ign = frac(asfloat(0x4253ee82u) * frac(mad(asfloat(0x3d897143u), px_f.x + fk, asfloat(0x3bbf4590u) * (px_f.y + fk))));
        float3 wn = saturate(2.0f * (abs(n_base) - 0.5f));
        float t_xy = wn.x + wn.y;
        float t_sum = t_xy + wn.z;
        float pick = t_sum * ign;
        float z_proj = exp2(mad(-p1e4.x, depth_c, -0.5f)) * pos_w.z;
        float u0 = (pick < wn.x) ? pos_w.y : pos_w.x;
        float v0 = (pick < wn.x || pick < t_xy) ? z_proj : pos_w.y;

        float anim = asfloat(0x3cc391d1u) * f608;
        float2 uv_n = float2(asfloat(0x3d99999au) * (s764x * u0), asfloat(0x3d99999au) * mad(s764x, v0, anim));
        float2 d_off = open_tex2d_f(t0, 0x0a80u).SampleLevel(s2, uv_n, 0.0f).yz;
        float mip = max(0.0f, log2(mad(sacc * depth_c, s764z, 1.0f)));
        Texture2D<float4> tex_ca = open_tex2d_f(t0, 0x1360u);
        float2 uv1 = float2((mad(s764x, u0, 0.5f) - anim) - d_off.x, mad(s764x, v0, 0.5f) - d_off.y);
        float2 uv2 = float2(mad(s764x, u0, anim) + d_off.x, mad(s764x, v0, d_off.y));
        float c_val = 0.5f * (tex_ca.SampleLevel(s2, uv1, mip).z + tex_ca.SampleLevel(s2, uv2, mip).z);
        float sc = s75c * c_val;
        return float2(sc * out_b, sc * out_a);
    }
    return float2(0.0f, 0.0f);
}

static float3 eval_ggx_ms_lobe(
    float ndv, float ndl, float ldh, float ndh,
    float alpha, float vis_v, float solid_angle_r,
    float3 f0, float f90,
    out float fres5_out)
{
    float a2 = alpha * alpha;
    float d_den = mad(alpha * ndh, alpha * ndh, mad(-ndh, ndh, 1.0f));
    float d_t   = mul_zs(alpha, rcp(d_den));
    float d_ggx = (asfloat(0x3ea2f983u) * (d_t * d_t)) * ndl;

    float vis_l = sqrt(mad(ndl * ndl, 1.0f - a2, a2));
    float v_ggx = mul_zs(0.5f, rcp(mad(vis_l, ndv, vis_v * ndl)));

    float a_num  = a2 * (ldh + asfloat(0x3a83126fu));
    float a_norm = mul_zs(a_num, rcp(mad(0.25f * solid_angle_r, mad(3.0f, alpha, solid_angle_r), a_num)));
    float dv     = (d_ggx * v_ggx) * a_norm;

    float fls = 1.0f - ldh; float fls2 = fls * fls; float fls5 = (fls2 * fls2) * fls;
    fres5_out = fls5;
    float3 F = mad(fls5, f90 - f0, f0);

    float pa = mad(alpha, asfloat(0x3f3bc212u), asfloat(0xc02784cbu));
    pa = mad(pa, alpha, asfloat(0x403168f1u));
    pa = mad(pa, alpha, asfloat(0xbe4fa051u));
    float pn = mad(ndl, asfloat(0x4090924fu), asfloat(0xc15b4140u));
    pn = mad(pn, ndl, asfloat(0x417e370du));
    pn = mad(pn, ndl, asfloat(0xc111d1a2u));
    pn = mad(pn, ndl, asfloat(0x404615a0u));
    float ms_k = rcp(mad((asfloat(0xbfbacd9fu) * ndl * pn) * alpha, pa, 1.0f)) - 1.0f;
    return (dv * F) * mad(ms_k, f0, 1.0f);
}

static float3 eval_albedo_blurred(
    uint t0, uint px_u, uint py_u,
    float lin_d, float2 screen_dims, float2 inv_fov_xy,
    float coat_w0, bool do_blur)
{
    Texture2D<float4> tex_alb = open_tex2d_f(t0, 0x0920u);
    float3 alb = tex_alb.Load(int3(px_u, py_u, 0)).xyz;
    if (!do_blur) return alb;

    float k_cw  = exp2(0.2f * log2(coat_w0));
    float d_sc  = asfloat(0x403504f3u) * lin_d;
    float rad_x = screen_dims.x * mul_zs(asfloat(0x399d4952u) * rcp(inv_fov_xy.x * d_sc), k_cw);
    float rad_y = screen_dims.y * mul_zs(asfloat(0x399d4952u) * rcp(inv_fov_xy.y * d_sc), k_cw);
    if (!(rad_x > 0.0f && rad_y > 0.0f)) return alb;

    float bn = open_tex2da_f(t0, 0x1120u).Load(int4(px_u & 63u, py_u & 63u, 0, 0)).x;
    uint sh_300;
    ByteAddressBuffer b_300 = open_raw(t0, 0x0300u, sh_300);
    uint f5f0 = b_300.Load(raw_addr(sh_300, 0x5f0u));

    uint s0_h = f5f0 * 1664525u + 1013904223u;
    uint s1_h = (s0_h + (uint)(8.0f * bn)) * 1664525u + 1013904223u;
    uint s2_h = s1_h * 1664525u + s0_h;
    uint s3_h = s2_h ^ (s2_h >> 16u);
    uint s4_h = s3_h * 1664525u + (s1_h ^ (s1_h >> 16u));
    uint s5_h = s4_h * 1664525u + s3_h;
    uint seed_xor = s5_h ^ (s5_h >> 16u);
    float seed_f  = (float)((s4_h & 0xffffu) ^ (s4_h >> 16u));

    float max_x = screen_dims.x - 1.0f;
    float max_y = screen_dims.y - 1.0f;
    float fpx   = (float)px_u;
    float fpy   = (float)py_u;
    float3 sum  = alb;

    [loop]
    for (uint i = 1u; i < 9u; i += 4u) {
        [unroll]
        for (uint j = 0u; j < 4u; ++j) {
            uint k = i + j;
            float u_r = frac(mad(asfloat(0x37800000u), seed_f, asfloat(0x3de38e39u) * ((float)k + 0.5f)));
            float ox  = mad(u_r, 2.0f, -1.0f);
            float oy  = mad(asfloat(0x30000000u), (float)(reversebits(k) ^ seed_xor), -1.0f);
            int tx = (int)clamp(mad(ox, rad_x, fpx), 0.0f, max_x);
            int ty = (int)clamp(mad(oy, rad_y, fpy), 0.0f, max_y);
            sum += tex_alb.Load(int3(tx, ty, 0)).xyz;
        }
    }
    return asfloat(0x3de38e39u) * sum;
}

static void accum_local_light(
    uint t0, uint sh128, uint sh130,
    ByteAddressBuffer b_t0_360, uint sh_t0_360,
    ByteAddressBuffer b_t0_3c0, uint sh_t0_3c0,
    uint l_base, uint l_10_x, uint l_fl24, uint l_30_w, uint l_50_y,
    uint gobo_slot, uint cookie_slot,
    float3 pos_cam, float3 view_i, float3 n_base, float3 n_spec2, float3 n_coat,
    float3 f0, float f90, float3 sss_trans,
    float ndv_base, float ndv_s2, float ndv_coat,
    float rough_s2, float r_ovr, float r_base, float a_base, float r_coat, float cookie_r,
    float s2_w, float coat_w, float desat_w,
    bool has_s2, bool has_coat, bool need_back,
    float d2_l, float d2_gobo, float3 L_c,
    float diff_att, float back_att, float spec_att, float solid_k, float b_dot,
    float3 L_s_use, float3 L_s2_use, float3 L_coat_use,
    float3 gobo_c, float3 cook_d, float3 cook_s,
    inout float3 acc_diff, inout float3 acc_spec, inout float3 acc_sss_raw)
{
    float4 l_col4 = asfloat(b_t0_3c0.Load4(raw_addr(sh_t0_3c0, (l_10_x & 0x1ffu) << 4u)));
    float3 l_rgb  = l_col4.xyz * l_col4.w;
    uint   l_40_z = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x48u));
    float  sss_k  = f16tof32((l_40_z << 5u) & 0x7fe0u);

    if (gobo_slot != 0u) {
        uint g_tint = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x40u)) & 0x00ffffffu;
        if (g_tint != 0u) {
            float3 gt = asfloat(0x3b808081u) * float3((float)(g_tint & 0xffu), (float)((g_tint >> 8u) & 0xffu), (float)((g_tint >> 16u) & 0xffu));
            gobo_c = saturate(gt + (1.0f - gobo_c.y)) * gobo_c.x;
        }
        uint  l_30_y = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 52u));
        float l_60_y = asfloat(b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x64u)));
        float g_fade = saturate(mad(f16tof32(l_30_y), d2_gobo, l_60_y));
        gobo_c = mad(g_fade, 1.0f - gobo_c, gobo_c);
        l_rgb *= gobo_c;
        sss_k = (asfloat(0x3eaaaaabu) * sss_k) * (gobo_c.x + gobo_c.y + gobo_c.z);
    }

    float3 abs_t = float3(1.0f, 1.0f, 1.0f);
    if ((l_fl24 & 0x00040000u) != 0u) {
        float3 water_sigma = eval_water_sigma(t0, sh128, sh130, pos_cam);
        abs_t = exp2((asfloat(0xbfb8aa3bu) * water_sigma) * sqrt(d2_l));
        float up_l = max(-L_c.z, 0.0f);
        abs_t *= (up_l * up_l) * up_l;
    }

    float3 l_d_col    = abs_t * l_rgb;
    float3 l_s_col    = l_d_col;
    float3 l_coat_col = l_d_col;
    if (cookie_slot != 0u) {
        float ck_str = asfloat(0x3b808081u) * (float)((l_50_y >> 9u) & 0xffu);
        l_d_col *= mad(ck_str, cook_d - 1.0f, 1.0f);
        float fb = saturate(10.0f * (abs(cookie_r - r_base) - asfloat(0x3dcccccd)));
        float fc = saturate(10.0f * (abs(cookie_r - r_coat) - asfloat(0x3dcccccd)));
        l_s_col    *= mad(fb, 1.0f - cook_s, cook_s);
        l_coat_col *= mad(fc, 1.0f - cook_s, cook_s);
    }
    float ls_lum = mad(asfloat(0x3d93a92au), l_s_col.z, mad(asfloat(0x3e59999au), l_s_col.x, asfloat(0x3f372474u) * l_s_col.y));
    l_s_col = mad(desat_w, ls_lum - l_s_col, l_s_col);
    float lc_lum = mad(asfloat(0x3d93a92au), l_coat_col.z, mad(asfloat(0x3e59999au), l_coat_col.x, asfloat(0x3f372474u) * l_coat_col.y));
    l_coat_col = mad(desat_w, lc_lum - l_coat_col, l_coat_col);

    // Back-scatter SSS term
    float3 back_term = float3(0.0f, 0.0f, 0.0f);
    if (need_back) {
        float back_w = (asfloat(0x3b808081u) * back_att) * (float)((l_30_w >> 16u) & 0xffu);
        float b_ph   = mad(asfloat(0x3f3fffffu), rcp(exp2(1.5f * log2(1.25f + b_dot))), 2.0f);
        back_term    = ((asfloat(0x3e2ff19au) * sss_trans) * b_ph) * back_w;
    }

    // Base GGX specular lobe
    float3 H_s   = normalize(L_s_use - view_i);
    float  ndl_s = saturate(dot(n_base, L_s_use));
    float  ldh_s = saturate(dot(L_s_use, H_s));
    float  ndh_s = saturate(dot(n_base, H_s));
    float  vv_b  = sqrt(mad(ndv_base * ndv_base, 1.0f - a_base * a_base, a_base * a_base));
    float  solid_r = f16tof32(l_40_z >> 16u) * solid_k;
    float  fres1;
    float3 spec_l = eval_ggx_ms_lobe(ndv_base, ndl_s, ldh_s, ndh_s, a_base, vv_b, solid_r, f0, f90, fres1);
    float3 one_m_f = 1.0f - mad(fres1, f90 - f0, f0);

    // Optional secondary specular lobe (blend with base by s2_w)
    if (has_s2) {
        float  r_s2_l = (r_ovr > 0.0f) ? mad(r_ovr, 1.0f - rough_s2, rough_s2) : rough_s2;
        float  a_s2   = max(asfloat(0x3a83126fu), r_s2_l * r_s2_l);
        float3 H_s2   = normalize(L_s2_use - view_i);
        float  ndl_s2 = saturate(dot(n_spec2, L_s2_use));
        float  ldh_s2 = saturate(dot(L_s2_use, H_s2));
        float  ndh_s2 = saturate(dot(n_spec2, H_s2));
        float  vv_s2  = sqrt(mad(ndv_s2 * ndv_s2, 1.0f - a_s2 * a_s2, a_s2 * a_s2));
        float  fres2;
        float3 spec2  = eval_ggx_ms_lobe(ndv_s2, ndl_s2, ldh_s2, ndh_s2, a_s2, vv_s2, solid_r, f0, f90, fres2);
        spec_l  = mad(s2_w, spec2 - spec_l, spec_l);
        one_m_f = mad(s2_w, (f90 - f0) * (fres1 - fres2), one_m_f);
    }

    float3 diff_brdf = asfloat(0x3ea2f983u) * one_m_f;
    float3 sss_brdf  = one_m_f;
    float3 spec_tot  = spec_l * l_s_col;

    // Optional clearcoat lobe (F0_coat = 0.02 + 0.98*(1-ldh)^5)
    if (has_coat) {
        float  a_coat = max(asfloat(0x3a83126fu), r_coat * r_coat);
        float3 H_c    = normalize(L_coat_use - view_i);
        float  ndl_c2 = saturate(dot(n_coat, L_coat_use));
        float  ldh_c  = saturate(dot(L_coat_use, H_c));
        float  ndh_c  = saturate(dot(n_coat, H_c));
        float  ac2    = a_coat * a_coat;
        float  dc_den = mad(a_coat * ndh_c, a_coat * ndh_c, mad(-ndh_c, ndh_c, 1.0f));
        float  dc_t   = mul_zs(a_coat, rcp(dc_den));
        float  dc_ggx = (asfloat(0x3ea2f983u) * (dc_t * dc_t)) * ndl_c2;
        float  vvc    = sqrt(mad(ndv_coat * ndv_coat, 1.0f - ac2, ac2));
        float  vlc    = sqrt(mad(ndl_c2   * ndl_c2,   1.0f - ac2, ac2));
        float  vc_ggx = mul_zs(0.5f, rcp(mad(vlc, ndv_coat, vvc * ndl_c2)));
        float  ac_num = ac2 * (ldh_c + asfloat(0x3a83126fu));
        float  ac_nrm = mul_zs(ac_num, rcp(mad(0.25f * solid_r, mad(3.0f, a_coat, solid_r), ac_num)));
        float  dvc    = (dc_ggx * vc_ggx) * ac_nrm;
        float  flc    = 1.0f - ldh_c; float flc2 = flc * flc;
        float  F_ct   = mad((flc2 * flc2), asfloat(0x3f7ae148u) * flc, asfloat(0x3ca3d70au));
        float  ct_att = mad(-F_ct, coat_w, 1.0f);
        diff_brdf *= ct_att;
        sss_brdf  *= ct_att;
        spec_tot   = mad(l_coat_col * (F_ct * coat_w), dvc, spec_tot * ct_att);
    }

    float sss_w = (l_col4.w * diff_att) * sss_k;
    acc_diff    = mad(mad(diff_brdf, diff_att, back_term), l_d_col, acc_diff);
    acc_spec    = mad(spec_tot, spec_att, acc_spec);
    acc_sss_raw = mad(sss_brdf, sss_w, acc_sss_raw);
}

PSOut main(float4 sv_pos : SV_Position) {
    const uint t0    = ud2.x;
    const uint t1    = ud2.y;
    const uint sh128 = ud4.x & 15u;
    const uint sh129 = (ud4.x >> 4u) & 15u;
    const uint sh130 = (ud4.x >> 8u) & 15u;

    const uint  px_u  = (uint)sv_pos.x;
    const uint  py_u  = (uint)sv_pos.y;
    const float fpx_c = (float)px_u + 0.5f;
    const float fpy_c = (float)py_u + 0.5f;

    // === Phase 1: Minimal G-Buffer decode + Camera-space geometry + Coat/SSS/Dual-lobe setup ===
    float3 n_base;
    float3 n_spec2;
    float3 n_coat;
    float3 f0;
    float3 pos_cam;
    float3 view_i;
    float3 sss_trans;
    float  rough_r0;
    float  rough_s2;
    float  rough_coat;
    float  coat_w;
    float  s2_w;
    float  ao_factor;
    float  ao_max;
    float  v17_mask;
    float  desat_w;
    float  rough_dfg;
    // misc_flags:
    //   bit 0:      no_tint_flag
    //   bit 1:      is_sub1
    //   bit 2..17:  obj_id (16 bits)
    //   bit 18..20: g_6c0 & 7
    //   bit 21:     (g_6c0 >> 6) & 1
    //   bit 22:     ibl_coat_sel == 3
    //   bit 23:     need_alb_blur (bit_hit && flag714 == 0 && !water_vis_bit)
    //   bit 24..30: sss_mat (7 bits)
    uint   misc_flags;
    {
        uint sh_t0_300, sh_t1_080, sh_t0_1640, sh_t0_2c0, sh_t0_5a0;
        ByteAddressBuffer b_t0_300  = open_raw(t0, 0x0300u, sh_t0_300);
        ByteAddressBuffer b_t1_080  = open_raw(t1, 0x0080u, sh_t1_080);
        ByteAddressBuffer b_t0_1640 = open_cbv(t0, 0x1640u, sh_t0_1640);
        ByteAddressBuffer b_t0_2c0  = open_raw(t0, 0x02c0u, sh_t0_2c0);
        ByteAddressBuffer b_t0_5a0  = open_raw(t0, 0x05a0u, sh_t0_5a0);

        float4 g_norm = open_tex2d_f(t0, 0x1240u).Load(int3(px_u, py_u, 0));
        float4 g_da0  = open_tex2d_f(t0, 0x0da0u).Load(int3(px_u, py_u, 0));
        uint   g_6c0  = open_tex2d_u(t0, 0x06c0u).Load(int3(px_u, py_u, 0)).y;
        float4 g_fa0  = open_tex2d_f(t0, 0x0fa0u).Load(int3(px_u, py_u, 0));
        float4 g_bc0  = open_tex2d_f(t0, 0x0bc0u).Load(int3(px_u, py_u, 0));
        float  g_d    = abs(open_tex2d_f(t0, 0x0f80u).Load(int3(px_u, py_u, 0)).x);
        float4 g_13c0 = open_tex2d_f(t0, 0x13c0u).Load(int3(px_u, py_u, 0));

        n_base       = decode_oct12(g_norm.yzw);
        float3 n_ct0 = decode_oct12(g_da0.xyz);
        float coat_w0 = 1.0f - g_da0.w;

        uint  obj_id   = (((uint)(255.0f * g_fa0.w)) << 8u) | ((uint)(255.0f * g_fa0.z));
        float indoor_f = (((g_6c0 >> 3u) & 1u) == 1u) ? 1.0f : 0.0f;
        f0       = (g_bc0.xyz * g_bc0.xyz) * mad(-g_bc0.xyz, g_bc0.xyz, 2.0f);
        rough_r0 = 1.0f - g_norm.x;
        rough_s2 = g_13c0.y;

        float4 c_screen = asfloat(b_t1_080.Load4(raw_addr(sh_t1_080, 0x44u)));
        float4 r0 = asfloat(b_t1_080.Load4(raw_addr(sh_t1_080, 0x10u)));
        float4 r1 = asfloat(b_t1_080.Load4(raw_addr(sh_t1_080, 0x1cu)));
        float4 r2 = asfloat(b_t1_080.Load4(raw_addr(sh_t1_080, 0x2cu)));

        float ndc_x = mad(fpx_c + fpx_c, c_screen.z, -1.0f);
        float ndc_y = mad(-(fpy_c + fpy_c), c_screen.w, 1.0f);
        float3 ray = float3(
            mad(r0.x, ndc_x, mad(ndc_y, r0.y, r0.z)),
            mad(r1.x, ndc_x, mad(ndc_y, r1.y, r1.z)),
            mad(r1.w, ndc_x, mad(ndc_y, r2.x, r2.y)));

        float2 pzw   = r2.zw;
        float  pdiff = pzw.y - pzw.x;
        float  pprod = pzw.y * pzw.x;
        float  lin_d = mul_zs(pprod, rcp(mad(pdiff, g_d, pzw.x)));
        pos_cam = lin_d * ray;

        float inv_ray = rsqrt(mad(ray.z, ray.z, mad(ray.x, ray.x, ray.y * ray.y)));
        view_i = inv_ray * ray;

        bool is_sub1 = ((g_6c0 & 3u) == 1u);
        uint sub7    = g_6c0 & 7u;
        bool no_tint_flag = ((b_t0_300.Load(raw_addr(sh_t0_300, 0x70cu)) & 0x00200000u) == 0u);
        v17_mask = 0.0f;
        if (!no_tint_flag) {
            if (sub7 == 2u) {
                float g_alb_w = open_tex2d_f(t0, 0x0920u).Load(int3(px_u, py_u, 0)).w;
                v17_mask = (float)((((uint)(255.0f * g_alb_w)) >> 7u) & 1u);
            } else if (sub7 == 0u || is_sub1) {
                uint sh_540, sh_0e0;
                ByteAddressBuffer b_540 = open_raw(t0, 0x0540u, sh_540);
                ByteAddressBuffer b_0e0 = open_raw(t0, 0x00e0u, sh_0e0);
                uint inst = b_540.Load(raw_addr(sh_540, obj_id * 48u + 12u)) >> 16u;
                uint w24  = b_0e0.Load(raw_addr(sh_0e0, inst * 32u + 24u));
                v17_mask = asfloat(0x3b808081u) * (float)(w24 & 0xffu);
            }
        }

        // Water depth check (only needed for f0 darkening)
        uint2 vis_dims = b_t0_300.Load2(raw_addr(sh_t0_300, 0x384u));
        uint  vis_word = open_tex2d_u(t0, 0x07a0u).Load(int3(min(vis_dims.x - 1u, px_u), min(vis_dims.y - 1u, py_u >> 4u), 0)).x;
        bool  water_vis = ((vis_word & (1u << (py_u & 15u))) != 0u);
        float water_d  = 0.0f;
        if (water_vis) {
            float cam_z = asfloat(cb130[sh130 + 12u].z);  // t1 0x0180 + 0xc8
            float w_ovr = asfloat(cb128[sh128 + 147u].x); // t0 0x1620 + 0x930
            float w_z   = (w_ovr != -1.0f) ? w_ovr : asfloat(cb128[sh128 + 116u].w); // 0x74c
            float wd0   = open_tex2d_f(t0, 0x1480u).Load(int3(px_u, py_u, 0)).x;
            float wd1   = open_tex2d_f(t0, 0x0a60u).Load(int3(px_u, py_u, 0)).x;
            float w_hit = asfloat(0xc47a0000u);
            if (wd0 > 0.0f || wd1 > 0.0f) {
                if (wd1 > wd0) {
                    w_hit = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x370u)));
                } else {
                    w_hit = mad(mul_zs(pprod, rcp(mad(pdiff, wd0, pzw.x))), ray.z, -cam_z);
                }
            }
            if (w_hit != asfloat(0xc47a0000u)) w_z = w_hit;
            water_d = max(max((cam_z - pos_cam.z) + w_z, 0.0f), asfloat(0x38d1b717u));
        }

        // Pixel bitmask (t0 0x01a0) & SSS material table (t0 0x05a0)
        uint pix_idx  = (uint)mad(c_screen.x, (float)py_u, (float)px_u);
        uint bit_word = asuint(open_tbuf_f(t0, 0x01a0u).Load(pix_idx >> 5u).x);
        bool bit_hit  = (bit_word & (1u << (pix_idx & 31u))) != 0u;

        uint u168     = (uint)(255.0f * g_13c0.x);
        uint sss_mat  = u168 & 127u;
        uint sss_flag = u168 & 128u;
        float3 sss_mfp = asfloat(0x3a83126fu) * asfloat(b_t0_5a0.Load3(raw_addr(sh_t0_5a0, sss_mat * 48u + 16u)));

        uint u_fa0_x = (uint)(255.0f * g_fa0.x);
        uint flag714 = 0u;
        if (sss_flag == 0u && !bit_hit) {
            ao_factor = 1.0f;
            if ((u_fa0_x & 128u) == 0u) {
                // Tangent-space octahedron perturbation around n_base
                float2 o2 = float2(
                    mad(asfloat(0x3c810204u), (float)u_fa0_x, -1.0f),
                    mad(asfloat(0x3c810204u), (float)((uint)(255.0f * g_fa0.y)), -1.0f));
                float u_t = 0.5f * (o2.x + o2.y);
                float v_t = 0.5f * (o2.x - o2.y);
                float w_t = (1.0f - abs(u_t)) - abs(v_t);
                float3 tn = float3(u_t, v_t, w_t) * rsqrt(mad(w_t, w_t, mad(u_t, u_t, v_t * v_t)));
                float sgn = (n_base.z >= 0.0f) ? 1.0f : -1.0f;
                float a_o = rcp(sgn + n_base.z);
                float b_o = (a_o * n_base.y) * n_base.x;
                float3 b1 = float3(mad((sgn * n_base.x) * n_base.x, a_o, -1.0f), sgn * b_o, sgn * n_base.x);
                float3 b2 = float3(b_o, mad(a_o * n_base.y, n_base.y, -sgn), n_base.y);
                n_spec2   = tn.x * b1 + tn.y * b2 + tn.z * n_base;
            } else {
                n_spec2 = n_base;
            }
        } else {
            n_spec2   = n_base;
            ao_factor = asfloat(0x3c820821u) * (float)(u_fa0_x & 63u);
            flag714   = (u_fa0_x >> 6u) & 1u;
        }

        // Secondary specular blend weight (t0 0x0540 -> 0x0040 -> 0x01e0)
        float s2_blend = 0.0f;
        if (is_sub1 && obj_id != 0xffffu) {
            uint sh_540, sh_040, sh_1e0;
            ByteAddressBuffer b_540 = open_raw(t0, 0x0540u, sh_540);
            ByteAddressBuffer b_040 = open_raw(t0, 0x0040u, sh_040);
            ByteAddressBuffer b_1e0 = open_raw(t0, 0x01e0u, sh_1e0);
            uint i28  = b_540.Load(raw_addr(sh_540, obj_id * 48u + 28u)) >> 16u;
            uint id40 = b_040.Load(raw_addr(sh_040, i28 * 416u + 356u));
            s2_blend  = asfloat(b_1e0.Load(raw_addr(sh_1e0, id40 * 60u + 52u)));
        }
        rough_dfg = mad(s2_blend, rough_s2 - rough_r0, rough_r0);
        s2_w      = (water_vis ? 0.0f : (s2_blend * g_da0.w)) * (1.0f - g_bc0.w);

        // Coat normal & base normal blend
        float coat_w_eff = coat_w0;
        n_coat = n_ct0;
        if (bit_hit) {
            float3 nc_mix = mad(coat_w0, n_ct0 - n_base, n_base);
            n_coat = nc_mix * rsqrt(dot(nc_mix, nc_mix));
            coat_w_eff = coat_w0 * asfloat(cb129[sh129 + 3u].y);
            if (flag714 != 0u) {
                float3 nb_mix = mad(coat_w0, n_coat - n_base, n_base);
                n_base = nb_mix * rsqrt(dot(nb_mix, nb_mix));
            }
        }
        bool need_alb_blur = bit_hit && (flag714 == 0u) && !water_vis;

        float ct_th = f16tof32(b_t0_2c0.Load(raw_addr(sh_t0_2c0, 0x1f8u)) >> 16u);
        coat_w = saturate(coat_w_eff * rcp_pos_inf(asfloat(0x3f010101u) - ct_th));

        // SSS transmittance profile
        sss_trans = float3(0.0f, 0.0f, 0.0f);
        if (any(sss_mfp > 0.0f)) {
            float3 tp = asfloat(b_t0_5a0.Load3(raw_addr(sh_t0_5a0, sss_mat * 48u + 36u)));
            float thick = mad(tp.z - tp.y, exp2(mul_zs(tp.x, log2(1.0f - g_13c0.w))), tp.y);
            float3 e_s = exp2((asfloat(0xbef6384fu) * thick) * rcp(max(asfloat(0x38d1b717u), sss_mfp)));
            sss_trans = (0.25f * e_s) * mad(e_s, e_s, 3.0f);
        }

        // Coat roughness & stochastic coat IBL selector
        rough_coat = 0.0f;
        bool ibl_coat_sel3 = false;
        if (coat_w > 0.0f) {
            float cr_k = asfloat(cb129[sh129 + 2u].x) * coat_w;
            rough_coat = mad(saturate(cr_k * cr_k), asfloat(cb129[sh129 + 1u].w) - rough_r0, rough_r0);

            uint f5f0 = b_t0_300.Load(raw_addr(sh_t0_300, 0x5f0u));
            float fk = asfloat(0x40b2d2d8u) * (float)((f5f0 + 18u) & 63u);
            float ign = frac(mad(asfloat(0x3d897143u), (float)(int)fpx_c + fk, asfloat(0x3bbf4590u) * ((float)(int)fpy_c + fk)));
            if (ign >= 1.0f) ign = asfloat(0x3f7fffffu);
            float h = frac(asfloat(0x4253ee82u) * ign);
            if (h < saturate(5.0f * coat_w) && sub7 != 2u) {
                ibl_coat_sel3 = true;
            }

            f0 = mad(coat_w, water_darken_fixed(f0) - f0, f0);
        }
        if (water_d > 0.0f) {
            f0 = water_darken_fixed(f0);
        }

        desat_w = 0.0f;
        if (obj_id != 0xffffu) {
            uint sh_540, sh_0e0;
            ByteAddressBuffer b_540 = open_raw(t0, 0x0540u, sh_540);
            ByteAddressBuffer b_0e0 = open_raw(t0, 0x00e0u, sh_0e0);
            uint inst = b_540.Load(raw_addr(sh_540, obj_id * 48u + 12u)) >> 16u;
            uint fl4  = b_0e0.Load(raw_addr(sh_0e0, inst * 32u + 4u));
            if (((fl4 >> 2u) & 1u) == 1u) {
                desat_w = asfloat(b_t0_1640.Load(raw_addr(sh_t0_1640, 0x1ecu)));
            }
        }

        float ao_1400 = open_tex2d_f(t0, 0x1400u).Load(int3(px_u, py_u, 0)).x;
        ao_max = max(indoor_f, ao_1400);

        misc_flags = (no_tint_flag ? 1u : 0u)
                   | (is_sub1 ? 2u : 0u)
                   | ((obj_id & 0xffffu) << 2u)
                   | (sub7 << 18u)
                   | (((g_6c0 >> 6u) & 1u) << 21u)
                   | (ibl_coat_sel3 ? (1u << 22u) : 0u)
                   | (need_alb_blur ? (1u << 23u) : 0u)
                   | (sss_mat << 24u);
    }

    // === Phase 2: Clustered local light loop ===
    float3 acc_diff    = float3(0.0f, 0.0f, 0.0f);
    float3 acc_spec    = float3(0.0f, 0.0f, 0.0f);
    float3 acc_sss_raw = float3(0.0f, 0.0f, 0.0f);
    {
        Texture3D<uint4> tex_grid = open_tex3d_u(t1, 0x0140u);
        uint gx = (uint)(0.125f * fpx_c);
        uint gy = (uint)(0.125f * fpy_c);
        uint grid_hdr = tex_grid.Load(int4(gx, gy, 0, 0)).x;

        if (grid_hdr != 0xffffffffu) {
            uint my_lo = grid_hdr & 0xffffu;
            uint my_hi = grid_hdr >> 16u;
            uint w_lo = WaveActiveMin(my_lo);
            uint w_hi = WaveActiveMax(my_hi);

            if (w_lo <= w_hi) {
                uint sh_t0_360, sh_t0_3c0;
                ByteAddressBuffer b_t0_360 = open_raw(t0, 0x0360u, sh_t0_360);
                ByteAddressBuffer b_t0_3c0 = open_raw(t0, 0x03c0u, sh_t0_3c0);
                Texture2D<float4> tex_c80  = open_tex2d_f(t0, 0x0c80u);

                bool  no_tint_flag  = (misc_flags & 1u) != 0u;
                bool  is_sub1       = (misc_flags & 2u) != 0u;
                bool  g6c0_b6       = ((misc_flags >> 21u) & 1u) != 0u;
                bool  ibl_coat_sel3 = ((misc_flags >> 22u) & 1u) != 0u;
                bool  has_coat      = (coat_w > 0.0f);
                bool  has_s2        = (s2_w != 0.0f);
                bool  has_sss_tr    = any(sss_trans > 0.0f);

                float f90 = saturate(16.5f * (f0.x + f0.y + f0.z));
                float ndv_base = max(asfloat(0x38d1b717u), abs(-dot(view_i, n_base)));
                float ndv_s2   = clamp(abs(-dot(view_i, n_spec2)), asfloat(0x38d1b717u), 1.0f);
                float ndv_coat = clamp(abs(-dot(view_i, n_coat)),  asfloat(0x38d1b717u), 1.0f);
                float base_clod_0 = mad(asfloat(cb129[sh129 + 1u].z) - asfloat(cb129[sh129 + 1u].y), rough_r0, asfloat(cb129[sh129 + 1u].y));

                for (uint w = w_lo; w <= w_hi; ++w) {
                    uint lane_mask = (w >= my_lo && w <= my_hi)
                        ? tex_grid.Load(int4(gx, gy, w + 1u, 0)).x
                        : 0u;
                    uint wave_mask = WaveActiveBitOr(lane_mask);
                    while (wave_mask != 0u) {
                        uint bit   = firstbitlow(wave_mask);
                        uint bit_m = 1u << bit;
                        wave_mask ^= bit_m;
                        if ((lane_mask & bit_m) == 0u) continue;

                        uint l_idx  = (w << 5u) + bit;
                        uint l_base = l_idx << 9u;

                        // Step 2.1: Position, flag gating, and clipping planes
                        uint4 l_00   = b_t0_360.Load4(raw_addr(sh_t0_360, l_base));
                        uint4 l_10   = b_t0_360.Load4(raw_addr(sh_t0_360, l_base + 16u));
                        uint  l_fl24 = l_10.z;

                        float3 to_l = asfloat(l_00.xyz) - pos_cam;
                        float  vis_w = 0.0f;
                        bool pass_sub = is_sub1 || ((l_fl24 & 0x00020000u) == 0u);
                        if (pass_sub && !(is_sub1 && (((l_fl24 >> 26u) & 1u) == 1u))) {
                            float vw = 1.0f;
                            if (!no_tint_flag) {
                                if (((l_fl24 >> 22u) & 1u) == 1u) vw = v17_mask;
                                if (((l_fl24 >> 23u) & 1u) == 1u) vw = 1.0f - v17_mask;
                            }
                            if (((l_fl24 >> 20u) & 1u) == 1u) vw *= ao_max;
                            if (((l_fl24 >> 21u) & 1u) == 1u) vw *= (1.0f - ao_max);
                            if ((l_fl24 & 0x01000000u) != 0u) {
                                uint n_planes = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 60u)) >> 24u;
                                float pl_w = 1.0f;
                                for (uint pi = 0u; pi < n_planes; ++pi) {
                                    float4 pl = asfloat(b_t0_360.Load4(raw_addr(sh_t0_360, l_base + ((pi << 5u) | 16u) + 0x90u)));
                                    float pd = saturate(dot(pl.xyz, -to_l) + pl.w);
                                    pl_w *= pd * pd;
                                }
                                if (((l_fl24 >> 27u) & 1u) == 1u) pl_w = 1.0f - pl_w;
                                vw *= pl_w;
                            }
                            vis_w = vw;
                        }
                        if (vis_w == 0.0f) continue;

                        // Step 2.2: Tiled compressed shadow map lookup + back-scatter shadow flag
                        uint  l_50_y  = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x54u));
                        uint  sh_slot = l_50_y & 0x1ffu;
                        float sh_att  = 1.0f;
                        if (sh_slot != 0x1ffu) {
                            uint sh_t1_060, sh_t0_1640_s;
                            ByteAddressBuffer b_t1_060   = open_raw(t1, 0x0060u, sh_t1_060);
                            ByteAddressBuffer b_t0_1640s = open_cbv(t0, 0x1640u, sh_t0_1640_s);
                            uint sh_mode_flag = b_t0_1640s.Load(raw_addr(sh_t0_1640_s, 0x88u));
                            int2 sh_off = asint(b_t1_060.Load2(raw_addr(sh_t1_060, sh_slot << 3u)));
                            int2 q = int2((int)fpx_c, (int)fpy_c) + sh_off;
                            uint sh_v = open_tex2d_u(t0, 0x0f20u).Load(int3(q.x / 8, q.y / 8, 0)).x;
                            uint mbit = sh_mode_flag & 1u;
                            float s_lo, s_hi;
                            if (sh_v <= 255u) {
                                float sc = (float)sh_v * rcp((mbit == 1u) ? 15.0f : 255.0f);
                                s_lo = sc; s_hi = sc;
                            } else {
                                uint sh_tile_w = b_t0_1640s.Load(raw_addr(sh_t0_1640_s, 0x50u));
                                uint tid  = sh_v - 256u;
                                uint ty   = tid / sh_tile_w;
                                uint tx   = tid - ty * sh_tile_w;
                                uint divx = mbit + 1u;
                                uint sx   = (uint)((int)fpx_c) / divx;
                                uint lx   = tx * ((mbit != 0u) ? 4u : 8u) + (sx & ((mbit != 0u) ? 3u : 7u));
                                uint ly   = (ty << 3u) + ((uint)((int)fpy_c) & 7u);
                                uint rawp = open_tex2d_u(t0, 0x1220u).Load(int3(lx, ly, 0)).x;
                                if (mbit == 0u) {
                                    float sc = asfloat(0x3b808081u) * (float)rawp;
                                    s_lo = sc; s_hi = sc;
                                } else {
                                    s_lo = asfloat(0x3d888889u) * (float)(rawp & 15u);
                                    s_hi = asfloat(0x3d888889u) * (float)((rawp >> 4u) & 15u);
                                }
                            }
                            sh_att = ((((uint)((int)fpx_c)) & 1u) == 1u) ? s_hi : s_lo;
                        }
                        uint  l_60_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x60u));
                        float sh_str = asfloat(0x3b808081u) * (float)(l_60_x >> 24u);
                        bool back_sh_ok = false;
                        uint bsh_idx = (l_10.x >> 9u) & 0x1ffu;
                        if (bsh_idx != 0x1ffu && sh_str >= 0.5f) {
                            if (g6c0_b6) {
                                uint sh_000;
                                ByteAddressBuffer b_000 = open_raw(t0, 0x0000u, sh_000);
                                back_sh_ok = ((b_000.Load(raw_addr(sh_000, bsh_idx * 136u)) >> 3u) & 1u) != 0u;
                            } else {
                                back_sh_ok = true;
                            }
                        }

                        float vis_sh = mad(sh_str, sh_att - 1.0f, 1.0f) * vis_w;
                        if (vis_sh == 0.0f) continue;

                        // Step 2.3: Roughness override & light orthonormal frame
                        uint  l_type  = l_fl24 >> 30u;
                        uint  l_40_w  = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x4cu));
                        float r_ovr   = asfloat(0x3b808081u) * (float)(l_40_w >> 24u);
                        float r_base  = (r_ovr > 0.0f) ? mad(r_ovr, 1.0f - rough_r0, rough_r0) : rough_r0;
                        float a_base  = max(asfloat(0x3a83126fu), r_base * r_base);
                        float r_coat  = (has_coat && r_ovr > 0.0f) ? mad(r_ovr, 1.0f - rough_coat, rough_coat) : rough_coat;
                        float cookie_r = ibl_coat_sel3 ? r_coat : r_base;

                        uint4 l_20 = b_t0_360.Load4(raw_addr(sh_t0_360, l_base + 32u));
                        float3 l_dir_r = float3(f16tof32(l_10.y), f16tof32(l_10.y >> 16u), f16tof32(l_fl24));
                        float3 l_dir   = l_dir_r * rsqrt(dot(l_dir_r, l_dir_r));
                        float3 l_up_r  = float3(f16tof32(l_20.x), f16tof32(l_20.x >> 16u), f16tof32(l_20.y));
                        float3 l_up    = l_up_r * rsqrt(dot(l_up_r, l_up_r));
                        float  l_rad   = f16tof32(l_20.w);
                        float  l_len   = f16tof32(l_20.w >> 16u);
                        float  l_rad2  = l_rad * l_rad;

                        float s73_f = (float)((l_10.x >> 18u) & 15u);
                        float coat_clod = has_coat ? saturate(asfloat(0x3f8b2164u) * (r_coat + asfloat(0xbda3d70au))) : 0.0f;
                        float clod  = s73_f * (ibl_coat_sel3 ? coat_clod : base_clod_0);

                        float  d2_l   = dot(to_l, to_l);
                        float  inv_dl = rsqrt(d2_l);
                        float3 L_c    = to_l * inv_dl;
                        float  ndl_c  = dot(n_base, L_c);
                        float  l_proj = dot(l_dir, to_l);

                        float3 refl_base = view_i - (2.0f * dot(view_i, n_base)) * n_base;

                        uint  l_30_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 48u));
                        float s42_f  = asfloat(b_t0_360.Load(raw_addr(sh_t0_360, l_base + 56u)));
                        uint  l_30_w = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 60u));
                        float s38_f  = asfloat(b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x58u)));
                        float v90_f  = f16tof32(l_00.w);
                        float v91_f  = f16tof32(l_30_w);
                        uint  gobo_slot   = l_30_x & 0x00ffffffu;
                        uint  cookie_slot = l_40_w & 0x00ffffffu;
                        bool  need_back   = back_sh_ok && has_sss_tr;

                        // 2-level binary split (odd: Type 3 / Type 1; even: Type 2 / Type 0)
                        // accumulates inside each arm so zero 26-float light outputs cross arms.
                        if ((l_type & 1u) != 0u) {
                            float  diff_att = 0.0f;
                            float  back_att = 0.0f;
                            float  spec_att = 0.0f;
                            float  solid_k  = 1.0f;
                            float  valid_l  = 0.0f;
                            float  b_dot    = dot(-view_i, L_c);
                            float3 L_s_use    = L_c;
                            float3 L_s2_use   = L_c;
                            float3 L_coat_use = L_c;
                            float3 gobo_c   = float3(1.0f, 1.0f, 1.0f);
                            float3 cook_d   = float3(1.0f, 1.0f, 1.0f);
                            float3 cook_s   = float3(1.0f, 1.0f, 1.0f);

                            if (l_type == 3u) {
                                // Type 3: Rectangular area light (streaming Girard solid angle)
                                if (l_proj < 0.0f) {
                                    float3 l_right = float3(l_up.z * l_dir.y - l_up.y * l_dir.z,
                                                            l_up.x * l_dir.z - l_up.z * l_dir.x,
                                                            l_up.y * l_dir.x - l_up.x * l_dir.y);
                                    float w_h = l_rad;
                                    float h_h = l_len;
                                    float p_u = dot(l_up,    -to_l);
                                    float p_r = dot(l_right, -to_l);
                                    float cu_e = (p_u >= 0.0f) ? w_h : -w_h;
                                    float cr_e = (p_r >= 0.0f) ? h_h : -h_h;

                                    float3 e0 = normalize((-to_l) - p_r * l_right - cu_e * l_up);
                                    float3 e1 = normalize((-to_l) - p_u * l_up    - cr_e * l_right);
                                    float  a_u = dot(l_up,    e0) * ((p_u >= 0.0f) ? -1.0f : 1.0f);
                                    float  a_r = dot(l_right, e1) * ((p_r >= 0.0f) ? -1.0f : 1.0f);
                                    float  s_u = saturate(mad(a_u, f16tof32(l_10.w), f16tof32(l_10.w >> 16u)));
                                    float  s_r = saturate(mad(a_r, f16tof32(l_20.z), f16tof32(l_20.z >> 16u)));

                                    float  dist_f = saturate(mad(-v90_f * d2_l, v90_f * d2_l, 1.0f));
                                    float  rect_w = ((vis_sh * saturate(mad(v91_f, d2_l, s42_f))) * mad(-2.0f, s_u, 3.0f) * mad(-2.0f, s_r, 3.0f))
                                                  * ((dist_f * s_u * s_r) * (dist_f * s_u * s_r));

                                    float3 ru = l_up * w_h;
                                    float3 rr = l_right * h_h;
                                    float3 c0 = normalize(to_l + ru + rr);
                                    float3 c1 = normalize(to_l - ru + rr);
                                    float3 n01 = normalize(cross(c0, c1));
                                    float d0 = dot(n_base, c0);
                                    float d1 = dot(n_base, c1);
                                    float pos_sum = saturate(d0) + saturate(d1) + 4.0f * saturate(ndl_c);
                                    float neg_sum = saturate(-d0) + saturate(-d1);
                                    float3 c2  = normalize(to_l - ru - rr);
                                    float3 n12 = normalize(cross(c1, c2));
                                    float  sa  = fast_acos(dot(n01, -n12));
                                    float d2 = dot(n_base, c2);
                                    pos_sum += saturate(d2);
                                    neg_sum += saturate(-d2);
                                    float3 c3  = normalize(to_l + ru - rr);
                                    float3 n23 = normalize(cross(c2, c3));
                                    sa += fast_acos(dot(n12, -n23));
                                    float d3 = dot(n_base, c3);
                                    pos_sum += saturate(d3);
                                    neg_sum += saturate(-d3);
                                    float3 n30 = normalize(cross(c3, c0));
                                    sa = max(0.0f, sa + fast_acos(dot(n23, -n30)) + fast_acos(dot(n30, -n01)) - asfloat(0x40c90fdbu));

                                    if (need_back) {
                                        float  b_dd  = saturate(mad(dot(l_dir, view_i), asfloat(0x3f8ccccdu), 0.2f)) + asfloat(0x3a83126fu);
                                        float3 b_pr  = mad(l_dir, -b_dd, view_i);
                                        float3 b_hp  = mad(b_pr, mul_zs(l_proj, rcp(dot(l_dir, b_pr))), -to_l);
                                        float3 b_v   = to_l + l_up * clamp(dot(l_up, b_hp), -w_h, w_h) + l_right * clamp(dot(l_right, b_hp), -h_h, h_h);
                                        b_dot        = dot(-view_i, b_v * rsqrt(dot(b_v, b_v)));
                                    }

                                    float  r_dot_d = saturate(dot(l_dir, refl_base)) + asfloat(0x3a83126fu);
                                    float3 r_proj  = mad(l_dir, -r_dot_d, refl_base);
                                    float3 hit_p   = mad(r_proj, mul_zs(l_proj, rcp(dot(l_dir, r_proj))), -to_l);
                                    float  hu_raw  = dot(l_up,    hit_p);
                                    float  hr_raw  = dot(l_right, hit_p);
                                    float3 sp_v    = to_l + l_up * clamp(hu_raw, -w_h, w_h) + l_right * clamp(hr_raw, -h_h, h_h);
                                    float  inv_sp  = rsqrt(dot(sp_v, sp_v) + asfloat(0x358637bdu));
                                    L_s_use = sp_v * inv_sp;

                                    if (has_s2) {
                                        float3 refl_s2 = view_i - (2.0f * dot(view_i, n_spec2)) * n_spec2;
                                        float  r2_d = saturate(dot(l_dir, refl_s2)) + asfloat(0x3a83126fu);
                                        float3 r2_p = mad(l_dir, -r2_d, refl_s2);
                                        float3 h2_p = mad(r2_p, mul_zs(l_proj, rcp(dot(l_dir, r2_p))), -to_l);
                                        float3 s2_v = to_l + l_up * clamp(dot(l_up, h2_p), -w_h, w_h) + l_right * clamp(dot(l_right, h2_p), -h_h, h_h);
                                        L_s2_use    = s2_v * rsqrt(dot(s2_v, s2_v) + asfloat(0x358637bdu));
                                    }

                                    float hu_ck = hu_raw;
                                    float hr_ck = hr_raw;
                                    if (has_coat) {
                                        float3 refl_coat = view_i - (2.0f * dot(view_i, n_coat)) * n_coat;
                                        float  rc_d = saturate(dot(l_dir, refl_coat)) + asfloat(0x3a83126fu);
                                        float3 rc_p = mad(l_dir, -rc_d, refl_coat);
                                        float3 hc_p = mad(rc_p, mul_zs(l_proj, rcp(dot(l_dir, rc_p))), -to_l);
                                        float  huc  = dot(l_up,    hc_p);
                                        float  hrc  = dot(l_right, hc_p);
                                        float3 sc_v = to_l + l_up * clamp(huc, -w_h, w_h) + l_right * clamp(hrc, -h_h, h_h);
                                        L_coat_use  = sc_v * rsqrt(dot(sc_v, sc_v) + asfloat(0x358637bdu));
                                        if (ibl_coat_sel3) { hu_ck = huc; hr_ck = hrc; }
                                    }

                                    solid_k  = inv_sp;
                                    spec_att = (inv_sp * inv_sp) * rect_w * saturate(-dot(l_dir, L_s_use));
                                    valid_l  = (s38_f * rect_w) * sa;
                                    diff_att = (asfloat(0x3d22f983u) * valid_l) * pos_sum;
                                    back_att = (asfloat(0x3da2f983u) * valid_l) * neg_sum;

                                    if (gobo_slot != 0u) {
                                        uint  l_50_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x50u));
                                        uint  l_70_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x70u));
                                        float s74_f  = f16tof32(l_50_x);
                                        float s28_f  = f16tof32(l_50_x >> 16u);
                                        float inv_den = 0.5f * rcp(1.0f - l_proj);
                                        float2 uv_g = float2(
                                            mad(f16tof32(l_70_x)       * (s28_f * p_r), inv_den, 0.5f),
                                            mad(-(f16tof32(l_70_x >> 16u) * (s74_f * p_u)), inv_den, 0.5f));
                                        gobo_c = open_bindless_2d(gobo_slot).SampleLevel(s0, uv_g, 0.0f).xyz;
                                    }
                                    if (cookie_slot != 0u) {
                                        uint  l_50_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x50u));
                                        uint2 l_70yz = b_t0_360.Load2(raw_addr(sh_t0_360, l_base + 0x74u));
                                        float s74_f  = f16tof32(l_50_x);
                                        float s28_f  = f16tof32(l_50_x >> 16u);
                                        float s50_f  = f16tof32(l_70yz.x);
                                        float s51_f  = f16tof32(l_70yz.x >> 16u);
                                        float s36_f  = f16tof32(l_70yz.y);
                                        float s49_f  = f16tof32(l_70yz.y >> 16u);
                                        Texture2D<float4> t_ck = open_bindless_2d(cookie_slot);
                                        float inv_1m = rcp(1.0f - l_proj);
                                        float ck_lod = s73_f * saturate((-0.5f * l_proj) * (s28_f + s74_f));
                                        float2 uv_d = float2(mad(s50_f * p_r, inv_1m, s36_f), mad(-(s51_f * p_u), inv_1m, s49_f));
                                        float2 uv_s = float2(mad(hr_ck, s50_f, s36_f), mad(-hu_ck, s51_f, s49_f));
                                        cook_d = t_ck.SampleLevel(s1, uv_d, ck_lod).xyz;
                                        cook_s = t_ck.SampleLevel(s1, uv_s, clod).xyz;
                                    }
                                }
                            } else {
                                // Type 1: Spot / disk area light
                                uint  l_40_x   = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x40u));
                                float disk_off = asfloat(0x3b808081u) * (float)(l_40_x >> 24u);
                                float3 to_dc   = to_l + l_dir * disk_off;
                                float  d2_dc   = dot(to_dc, to_dc);
                                float  rad_r   = mul_zs(l_rad2, rcp(l_rad2 + d2_dc));
                                float  u_c80   = mad((ndl_c < 0.0f) ? -sqrt(abs(ndl_c)) : sqrt(abs(ndl_c)), 0.5f, 0.5f);
                                float  v_c80   = sqrt(saturate(mad(rsqrt(rad_r), asfloat(0x3c257eb5u), asfloat(0xbc257eb5u))));
                                float2 c80_xy  = tex_c80.SampleLevel(s0, float2(u_c80, v_c80), 0.0f).xy;

                                uint sh_t0_140;
                                ByteAddressBuffer b_t0_140 = open_raw(t0, 0x0140u, sh_t0_140);
                                float  c_clip = asfloat(b_t0_140.Load(raw_addr(sh_t0_140, l_idx << 3u)));
                                float3 perp_a = mad(-l_dir, -l_proj, -to_l);
                                float  d_perp = sqrt(dot(perp_a, perp_a));

                                float  cone_c = saturate(dot(l_dir, -L_c));
                                float  cone_t = saturate(mad(cone_c, f16tof32(l_10.w), f16tof32(l_10.w >> 16u)));
                                float  cone_s = (cone_t * cone_t) * (cone_t * cone_t) * mad(-2.0f, cone_t * cone_t, 3.0f) + mad(-cone_t, cone_t, cone_t);
                                uint   l_50_w = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x5cu));
                                uint   l_40_y = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x44u));
                                float  rad_t  = saturate(max(0.0f, -l_proj - f16tof32(l_50_w >> 16u)) * f16tof32(l_50_w));
                                float  r_lo   = f16tof32(l_40_y >> 16u);
                                float  r_hi   = f16tof32(l_40_y);
                                float  r_cur  = mad((r_hi - r_lo) * (rad_t * rad_t), mad(-2.0f, rad_t, 3.0f), r_lo);
                                float  p_edge = saturate(r_cur * d_perp);
                                float  p_fade = mad(-(p_edge * p_edge), mad(-2.0f, p_edge, 3.0f), 1.0f);

                                float  dist_f = saturate(mad(-v90_f * d2_l, v90_f * d2_l, 1.0f));
                                float  dist_a = (dist_f * dist_f) * ((-l_proj <= c_clip) ? vis_sh : 0.0f) * saturate(mad(v91_f, d2_l, s42_f));
                                float  spot_w = (dist_a * cone_t * cone_s) * p_fade;

                                float  d_dc_l = dot(l_dir, to_dc);
                                if (need_back) {
                                    float  b_dd   = saturate(mad(dot(l_dir, view_i), asfloat(0x3f8ccccdu), 0.2f)) + asfloat(0x3a83126fu);
                                    float3 b_pr   = mad(l_dir, -b_dd, view_i);
                                    float3 b_hit  = mad(b_pr, mul_zs(-d_dc_l, rcp(dot(l_dir, b_pr))), -to_dc);
                                    float3 b_vec  = mad(saturate(l_rad * rsqrt(dot(b_hit, b_hit))), b_hit, to_dc);
                                    float  b_d2   = dot(b_vec, b_vec);
                                    float3 Lb     = (b_d2 > asfloat(0x38d1b717u)) ? (b_vec * rsqrt(b_d2)) : L_c;
                                    b_dot         = dot(-view_i, Lb);
                                }

                                float  r_dd   = saturate(dot(l_dir, refl_base)) + asfloat(0x3a83126fu);
                                float3 r_pr   = mad(l_dir, -r_dd, refl_base);
                                float3 hit_v  = mad(r_pr, mul_zs(d_dc_l, rcp(dot(l_dir, r_pr))), -to_dc);
                                float3 sp_v   = mad(saturate(l_rad * rsqrt(dot(hit_v, hit_v))), hit_v, to_dc);
                                float  inv_sp = rsqrt(dot(sp_v, sp_v) + asfloat(0x358637bdu));
                                L_s_use = sp_v * inv_sp;

                                if (has_s2) {
                                    float3 refl_s2 = view_i - (2.0f * dot(view_i, n_spec2)) * n_spec2;
                                    float  r2_dd = saturate(dot(l_dir, refl_s2)) + asfloat(0x3a83126fu);
                                    float3 r2_pr = mad(l_dir, -r2_dd, refl_s2);
                                    float3 h2_v  = mad(r2_pr, mul_zs(d_dc_l, rcp(dot(l_dir, r2_pr))), -to_dc);
                                    float3 s2_v  = mad(saturate(l_rad * rsqrt(dot(h2_v, h2_v))), h2_v, to_dc);
                                    L_s2_use     = s2_v * rsqrt(dot(s2_v, s2_v) + asfloat(0x358637bdu));
                                }

                                float3 hit_ck = hit_v;
                                if (has_coat) {
                                    float3 refl_coat = view_i - (2.0f * dot(view_i, n_coat)) * n_coat;
                                    float  rc_dd = saturate(dot(l_dir, refl_coat)) + asfloat(0x3a83126fu);
                                    float3 rc_pr = mad(l_dir, -rc_dd, refl_coat);
                                    float3 hc_v  = mad(rc_pr, mul_zs(d_dc_l, rcp(dot(l_dir, rc_pr))), -to_dc);
                                    float3 sc_v  = mad(saturate(l_rad * rsqrt(dot(hc_v, hc_v))), hc_v, to_dc);
                                    L_coat_use   = sc_v * rsqrt(dot(sc_v, sc_v) + asfloat(0x358637bdu));
                                    if (ibl_coat_sel3) hit_ck = hc_v;
                                }

                                solid_k  = inv_sp;
                                spec_att = (inv_sp * inv_sp) * spot_w;
                                valid_l  = (s38_f * rad_r) * spot_w;
                                diff_att = valid_l * c80_xy.x;
                                back_att = valid_l * c80_xy.y;

                                if (gobo_slot != 0u) {
                                    float3 l_right = float3(l_up.z * l_dir.y - l_up.y * l_dir.z,
                                                            l_up.x * l_dir.z - l_up.z * l_dir.x,
                                                            l_up.y * l_dir.x - l_up.x * l_dir.y);
                                    uint  l_70_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x70u));
                                    float g_z    = f16tof32(l_20.z >> 16u) * dot(l_dir, L_c);
                                    float g_s    = f16tof32(l_20.z);
                                    float inv_gz = rcp(g_z);
                                    float g_u    = (g_s * dot(l_right, L_c)) * inv_gz;
                                    float g_v    = (g_s * dot(l_up,    L_c)) * inv_gz;
                                    float2 g_sc  = 0.5f * float2(f16tof32(l_70_x), f16tof32(l_70_x >> 16u));
                                    gobo_c = open_bindless_2d(gobo_slot).SampleLevel(s3, float2(mad(g_sc.x, g_u, 0.5f), mad(-g_sc.y, g_v, 0.5f)), 0.0f).xyz;
                                }
                                if (cookie_slot != 0u) {
                                    float3 l_right = float3(l_up.z * l_dir.y - l_up.y * l_dir.z,
                                                            l_up.x * l_dir.z - l_up.z * l_dir.x,
                                                            l_up.y * l_dir.x - l_up.x * l_dir.y);
                                    uint  l_50_x = b_t0_360.Load(raw_addr(sh_t0_360, l_base + 0x50u));
                                    uint2 l_70yz = b_t0_360.Load2(raw_addr(sh_t0_360, l_base + 0x74u));
                                    float s74_f  = f16tof32(l_50_x);
                                    float s50_f  = f16tof32(l_70yz.x);
                                    float s51_f  = f16tof32(l_70yz.x >> 16u);
                                    float s36_f  = f16tof32(l_70yz.y);
                                    float s49_f  = f16tof32(l_70yz.y >> 16u);
                                    Texture2D<float4> t_ck = open_bindless_2d(cookie_slot);
                                    float d_off_c = -l_proj - disk_off;
                                    float inv_1p  = rcp(1.0f + d_off_c);
                                    float ck_lod  = s73_f * saturate(d_off_c * s74_f);
                                    float2 uv_d = float2(mad(s50_f * dot(l_right, -to_dc), inv_1p, s36_f),
                                                         mad(-(s51_f * dot(l_up,  -to_dc)), inv_1p, s49_f));
                                    float2 uv_s = float2(mad(dot(l_right, hit_ck), s50_f, s36_f),
                                                         mad(-dot(l_up,   hit_ck), s51_f, s49_f));
                                    cook_d = t_ck.SampleLevel(s1, uv_d, ck_lod).xyz;
                                    cook_s = t_ck.SampleLevel(s1, uv_s, clod).xyz;
                                }
                            }
                            if (valid_l > 0.0f) {
                                accum_local_light(
                                    t0, sh128, sh130, b_t0_360, sh_t0_360, b_t0_3c0, sh_t0_3c0,
                                    l_base, l_10.x, l_fl24, l_30_w, l_50_y, gobo_slot, cookie_slot,
                                    pos_cam, view_i, n_base, n_spec2, n_coat, f0, f90, sss_trans,
                                    ndv_base, ndv_s2, ndv_coat, rough_s2, r_ovr, r_base, a_base, r_coat, cookie_r,
                                    s2_w, coat_w, desat_w, has_s2, has_coat, need_back,
                                    d2_l, d2_l, L_c, diff_att, back_att, spec_att, solid_k, b_dot,
                                    L_s_use, L_s2_use, L_coat_use, gobo_c, cook_d, cook_s,
                                    acc_diff, acc_spec, acc_sss_raw);
                            }
                        } else {
                            float  diff_att = 0.0f;
                            float  back_att = 0.0f;
                            float  spec_att = 0.0f;
                            float  solid_k  = 1.0f;
                            float  valid_l  = 0.0f;
                            float  d2_gobo  = d2_l;
                            float  b_dot    = dot(-view_i, L_c);
                            float3 L_s_use    = L_c;
                            float3 L_s2_use   = L_c;
                            float3 L_coat_use = L_c;
                            float3 gobo_c   = float3(1.0f, 1.0f, 1.0f);
                            float3 cook_d   = float3(1.0f, 1.0f, 1.0f);
                            float3 cook_s   = float3(1.0f, 1.0f, 1.0f);

                            if (l_type == 2u) {
                                // Type 2: Capsule / tube area light
                                float3 seg_v = l_len * l_dir;
                                float3 p0_o  = to_l - 0.5f * seg_v;
                                float  seg_l2 = dot(seg_v, seg_v);
                                float  seg_p0 = dot(seg_v, p0_o);
                                float  t_seg  = saturate((-seg_p0) * rcp(seg_l2));
                                float3 to_cl  = mad(t_seg, seg_v, p0_o);
                                float  d2_cl  = dot(to_cl, to_cl);
                                float3 L_cl   = to_cl * rsqrt(d2_cl);
                                float  ndl_cl = dot(n_base, L_cl);
                                float  rad_r  = mul_zs(l_rad2, rcp(d2_cl));
                                float  u_c80  = mad((ndl_cl < 0.0f) ? -sqrt(abs(ndl_cl)) : sqrt(abs(ndl_cl)), 0.5f, 0.5f);
                                float  v_c80  = sqrt(saturate(mad(rsqrt(rad_r), asfloat(0x3c257eb5u), asfloat(0xbc257eb5u))));
                                float2 c80_xy = tex_c80.SampleLevel(s0, float2(u_c80, v_c80), 0.0f).xy;
                                float  len2   = l_len * l_len;

                                if (need_back) {
                                    float3 vb   = -view_i;
                                    float  vs   = dot(seg_v, vb);
                                    float  tb   = saturate(mad(vs, dot(vb, p0_o), -seg_p0) * rcp(mad(-vs, vs, len2)));
                                    float3 cpb  = mad(tb, seg_v, p0_o);
                                    float3 perb = mad(dot(cpb, vb), vb, -cpb);
                                    float3 bv   = mad(saturate(l_rad * rsqrt(dot(perb, perb))), perb, cpb);
                                    b_dot       = dot(vb, bv * rsqrt(dot(bv, bv)));
                                }

                                float3 rv_b  = mad(L_cl - refl_base, a_base * a_base, refl_base);
                                float  rv_s  = dot(seg_v, rv_b);
                                float  t_sp  = saturate(mad(rv_s, dot(rv_b, p0_o), -seg_p0) * rcp(mad(-rv_s, rv_s, len2)));
                                float3 cp_l  = mad(t_sp, seg_v, p0_o);
                                float3 per_s = mad(dot(cp_l, rv_b), rv_b, -cp_l);
                                float  k_sp  = saturate(l_rad * rsqrt(dot(per_s, per_s) + asfloat(0x38d1b717u)));
                                float3 sp_v  = mad(k_sp, per_s, cp_l);
                                float  inv_sp = rsqrt(dot(sp_v, sp_v) + asfloat(0x38d1b717u));
                                L_s_use = sp_v * inv_sp;

                                if (has_s2) {
                                    float  r_s2_l  = (r_ovr > 0.0f) ? mad(r_ovr, 1.0f - rough_s2, rough_s2) : rough_s2;
                                    float  a_s2_l  = max(asfloat(0x3a83126fu), r_s2_l * r_s2_l);
                                    float3 refl_s2 = view_i - (2.0f * dot(view_i, n_spec2)) * n_spec2;
                                    float3 rv2  = mad(L_cl - refl_s2, a_s2_l * a_s2_l, refl_s2);
                                    float  rs2  = dot(seg_v, rv2);
                                    float  t2   = saturate(mad(rs2, dot(rv2, p0_o), -seg_p0) * rcp(mad(-rs2, rs2, len2)));
                                    float3 cp2  = mad(t2, seg_v, p0_o);
                                    float3 pe2  = mad(dot(cp2, rv2), rv2, -cp2);
                                    float3 s2v  = mad(saturate(l_rad * rsqrt(dot(pe2, pe2) + asfloat(0x38d1b717u))), pe2, cp2);
                                    L_s2_use    = s2v * rsqrt(dot(s2v, s2v) + asfloat(0x38d1b717u));
                                }

                                float3 cp_ck     = cp_l;
                                float3 sp_v_ck   = sp_v;
                                float  inv_sp_ck = inv_sp;
                                float  r_ck      = r_base;
                                if (has_coat) {
                                    float  a_coat_l  = max(asfloat(0x3a83126fu), r_coat * r_coat);
                                    float3 refl_coat = view_i - (2.0f * dot(view_i, n_coat)) * n_coat;
                                    float3 rvc  = mad(L_cl - refl_coat, a_coat_l * a_coat_l, refl_coat);
                                    float  rsc  = dot(seg_v, rvc);
                                    float  tc   = saturate(mad(rsc, dot(rvc, p0_o), -seg_p0) * rcp(mad(-rsc, rsc, len2)));
                                    float3 cpc  = mad(tc, seg_v, p0_o);
                                    float3 pec  = mad(dot(cpc, rvc), rvc, -cpc);
                                    float3 scv  = mad(saturate(l_rad * rsqrt(dot(pec, pec) + asfloat(0x38d1b717u))), pec, cpc);
                                    float  invc = rsqrt(dot(scv, scv) + asfloat(0x38d1b717u));
                                    L_coat_use  = scv * invc;
                                    if (ibl_coat_sel3) {
                                        cp_ck = cpc; sp_v_ck = scv; inv_sp_ck = invc; r_ck = r_coat;
                                    }
                                }

                                float  dist_f = saturate(mad(-v90_f * d2_cl, v90_f * d2_cl, 1.0f));
                                float  cap_w  = (dist_f * dist_f) * vis_sh * saturate(mad(d2_cl, v91_f, s42_f));

                                d2_gobo  = d2_cl;
                                solid_k  = inv_sp;
                                spec_att = (inv_sp * inv_sp) * cap_w;
                                valid_l  = (s38_f * rad_r) * cap_w;
                                diff_att = valid_l * c80_xy.x;
                                back_att = valid_l * c80_xy.y;

                                if (gobo_slot != 0u || cookie_slot != 0u) {
                                    float3 l_right = float3(l_up.z * l_dir.y - l_up.y * l_dir.z,
                                                            l_up.x * l_dir.z - l_up.z * l_dir.x,
                                                            l_up.y * l_dir.x - l_up.x * l_dir.y);
                                    float  t_off  = asfloat(0x3b808081u) * (float)(l_30_x >> 24u);
                                    float3 p_cb   = mad(t_off, to_l - to_cl, to_cl);
                                    float3 cb_dir = float3(dot(l_right, p_cb), -dot(l_up, p_cb), dot(l_dir, p_cb));
                                    if (gobo_slot != 0u) {
                                        gobo_c = open_bindless_cube(gobo_slot).SampleLevel(s0, cb_dir, 0.0f).xyz;
                                    }
                                    if (cookie_slot != 0u) {
                                        TextureCube<float4> t_ck = open_bindless_cube(cookie_slot);
                                        cook_d = t_ck.SampleLevel(s2, cb_dir, 40.0f * l_rad).xyz;
                                        float3 sp_dir = mad(r_ck, cp_ck - sp_v_ck, sp_v_ck) * inv_sp_ck;
                                        float  b_dot_c = dot(sp_dir, cp_ck);
                                        float  t_int  = b_dot_c - sqrt(mad(b_dot_c, b_dot_c, l_rad2 - dot(cp_ck, cp_ck)));
                                        float3 hit_p  = mad(t_int, sp_dir, -to_l);
                                        float3 cb_s   = float3(-dot(l_right, hit_p), dot(l_up, hit_p), -dot(l_dir, hit_p));
                                        cook_s = t_ck.SampleLevel(s2, cb_s, clod).xyz;
                                    }
                                }
                            } else {
                                // Type 0: Sphere / point area light
                                float  rad_r  = mul_zs(l_rad2, rcp(d2_l));
                                float  u_c80  = mad((ndl_c < 0.0f) ? -sqrt(abs(ndl_c)) : sqrt(abs(ndl_c)), 0.5f, 0.5f);
                                float  v_c80  = sqrt(saturate(mad(rsqrt(rad_r), asfloat(0x3c257eb5u), asfloat(0xbc257eb5u))));
                                float2 c80_xy = tex_c80.SampleLevel(s0, float2(u_c80, v_c80), 0.0f).xy;

                                if (need_back) {
                                    float3 vb   = -view_i;
                                    float3 perb = mad(dot(to_l, vb), vb, -to_l);
                                    float3 bv   = mad(saturate(l_rad * rsqrt(dot(perb, perb))), perb, to_l);
                                    b_dot       = dot(vb, bv * rsqrt(dot(bv, bv)));
                                }

                                float3 per_s = mad(dot(to_l, refl_base), refl_base, -to_l);
                                float3 sp_v  = mad(saturate(l_rad * rsqrt(dot(per_s, per_s))), per_s, to_l);
                                float  inv_sp = rsqrt(dot(sp_v, sp_v));
                                L_s_use = sp_v * inv_sp;

                                if (has_s2) {
                                    float3 refl_s2 = view_i - (2.0f * dot(view_i, n_spec2)) * n_spec2;
                                    float3 pe2 = mad(dot(to_l, refl_s2), refl_s2, -to_l);
                                    float3 s2v = mad(saturate(l_rad * rsqrt(dot(pe2, pe2))), pe2, to_l);
                                    L_s2_use   = s2v * rsqrt(dot(s2v, s2v));
                                }

                                float3 L_ck = L_s_use;
                                if (has_coat) {
                                    float3 refl_coat = view_i - (2.0f * dot(view_i, n_coat)) * n_coat;
                                    float3 pec = mad(dot(to_l, refl_coat), refl_coat, -to_l);
                                    float3 scv = mad(saturate(l_rad * rsqrt(dot(pec, pec))), pec, to_l);
                                    L_coat_use = scv * rsqrt(dot(scv, scv));
                                    if (ibl_coat_sel3) L_ck = L_coat_use;
                                }

                                float  dist_f = saturate(mad(-v90_f * d2_l, v90_f * d2_l, 1.0f));
                                float  sph_w  = (dist_f * dist_f) * vis_sh * saturate(mad(v91_f, d2_l, s42_f));

                                solid_k  = inv_sp;
                                spec_att = (inv_sp * inv_sp) * sph_w;
                                valid_l  = (s38_f * rad_r) * sph_w;
                                diff_att = valid_l * c80_xy.x;
                                back_att = valid_l * c80_xy.y;

                                if (gobo_slot != 0u || cookie_slot != 0u) {
                                    float3 l_right = float3(l_up.z * l_dir.y - l_up.y * l_dir.z,
                                                            l_up.x * l_dir.z - l_up.z * l_dir.x,
                                                            l_up.y * l_dir.x - l_up.x * l_dir.y);
                                    float3 cb_dir = float3(dot(l_right, L_c), -dot(l_up, L_c), dot(l_dir, L_c));
                                    if (gobo_slot != 0u) {
                                        gobo_c = open_bindless_cube(gobo_slot).SampleLevel(s0, cb_dir, 0.0f).xyz;
                                    }
                                    if (cookie_slot != 0u) {
                                        TextureCube<float4> t_ck = open_bindless_cube(cookie_slot);
                                        cook_d = t_ck.SampleLevel(s2, cb_dir, 40.0f * l_rad).xyz;
                                        float3 sp_dir = mad(L_c - L_ck, cookie_r, L_ck);
                                        float  b_dot_c = dot(sp_dir, to_l);
                                        float  t_int  = b_dot_c - sqrt(mad(b_dot_c, b_dot_c, l_rad2 - d2_l));
                                        float3 hit_p  = mad(t_int, sp_dir, -to_l);
                                        float3 cb_s   = float3(-dot(l_right, hit_p), dot(l_up, hit_p), -dot(l_dir, hit_p));
                                        cook_s = t_ck.SampleLevel(s2, cb_s, clod).xyz;
                                    }
                                }
                            }
                            if (valid_l > 0.0f) {
                                accum_local_light(
                                    t0, sh128, sh130, b_t0_360, sh_t0_360, b_t0_3c0, sh_t0_3c0,
                                    l_base, l_10.x, l_fl24, l_30_w, l_50_y, gobo_slot, cookie_slot,
                                    pos_cam, view_i, n_base, n_spec2, n_coat, f0, f90, sss_trans,
                                    ndv_base, ndv_s2, ndv_coat, rough_s2, r_ovr, r_base, a_base, r_coat, cookie_r,
                                    s2_w, coat_w, desat_w, has_s2, has_coat, need_back,
                                    d2_l, d2_gobo, L_c, diff_att, back_att, spec_att, solid_k, b_dot,
                                    L_s_use, L_s2_use, L_coat_use, gobo_c, cook_d, cook_s,
                                    acc_diff, acc_spec, acc_sss_raw);
                            }
                        }
                    }
                }
            }
        }
    }

    // === Phase 3: Deferred Albedo Blur, Albedo LUT, Caustics, Dual-Lobe IBL, Rim, Bent-Normal, MRT Pack ===
    uint sh_t1_080, sh_t0_1640, sh_t0_2a0;
    ByteAddressBuffer b_t1_080  = open_raw(t1, 0x0080u, sh_t1_080);
    ByteAddressBuffer b_t0_1640 = open_cbv(t0, 0x1640u, sh_t0_1640);
    ByteAddressBuffer b_t0_2a0  = open_raw(t0, 0x02a0u, sh_t0_2a0);

    float4 c_screen = asfloat(b_t1_080.Load4(raw_addr(sh_t1_080, 0x44u)));
    float2 pzw      = asfloat(b_t1_080.Load2(raw_addr(sh_t1_080, 0x34u)));
    float  g_d      = abs(open_tex2d_f(t0, 0x0f80u).Load(int3(px_u, py_u, 0)).x);
    float  lin_d    = mul_zs(pzw.y * pzw.x, rcp(mad(pzw.y - pzw.x, g_d, pzw.x)));
    float3 pos_w    = pos_cam - asfloat(cb130[sh130 + 12u].xyz);

    // Deferred 9-tap blue-noise albedo pre-blur
    bool need_alb_blur = ((misc_flags >> 23u) & 1u) != 0u;
    float coat_w0_p3 = need_alb_blur ? (1.0f - open_tex2d_f(t0, 0x0da0u).Load(int3(px_u, py_u, 0)).w) : 0.0f;
    float2 inv_fov_xy = need_alb_blur ? asfloat(b_t1_080.Load2(raw_addr(sh_t1_080, 0x00u))) : float2(1.0f, 1.0f);
    float3 alb_blurred = eval_albedo_blurred(t0, px_u, py_u, lin_d, c_screen.xy, inv_fov_xy, coat_w0_p3, need_alb_blur);

    // Deferred underwater caustics
    float2 c_scales  = asfloat(b_t0_1640.Load2(raw_addr(sh_t0_1640, 0x1d8u)));
    float  caust_ibl = 0.0f;
    if (c_scales.x > 0.0f || c_scales.y > 0.0f) {
        float2 uv_g = c_screen.zw * float2((float)px_u + 1.0f, (float)py_u + 1.0f);
        uint4 g_pk = asuint(open_tex2d_f(t1, 0x0120u).GatherRed(s0, uv_g));
        float4 m_a = saturate(asfloat(0x3d042108u) * float4((float)((g_pk.x >> 6u) & 31u), (float)((g_pk.y >> 6u) & 31u), (float)((g_pk.z >> 6u) & 31u), (float)((g_pk.w >> 6u) & 31u)));
        float4 m_b = saturate(asfloat(0x3d042108u) * float4((float)((g_pk.x >> 11u) & 31u), (float)((g_pk.y >> 11u) & 31u), (float)((g_pk.z >> 11u) & 31u), (float)((g_pk.w >> 11u) & 31u)));
        if (any(m_a > 0.0f) || any(m_b > 0.0f)) {
            float2 c_res = eval_caustics(t0, sh128, c_screen.xy, pzw, float2((float)px_u, (float)py_u), px_u, py_u,
                                         lin_d, n_base, pos_w, g_pk, m_a, m_b, c_scales);
            caust_ibl = c_res.x;
            float caust_sun = c_res.y;
            if (caust_sun > 0.0f) {
                uint sh_t1_000, sh_t0_3a0;
                ByteAddressBuffer b_t1_000 = open_raw(t1, 0x0000u, sh_t1_000);
                ByteAddressBuffer b_t0_3a0 = open_raw(t0, 0x03a0u, sh_t0_3a0);
                float h_1d   = exp2(0.25f * log2(asfloat(0x3903126fu) * pos_w.z));
                float3 tr_1d = open_tex1d_f(t0, 0x1320u).SampleLevel(s0, h_1d, 0.0f).xyz;
                float3 c_12c = asfloat(b_t1_000.Load3(raw_addr(sh_t1_000, 0x12cu)));
                float3 c_110 = asfloat(b_t1_000.Load3(raw_addr(sh_t1_000, 0x110u)));
                float  c_054 = asfloat(b_t0_3a0.Load(raw_addr(sh_t0_3a0, 0x54u)));
                float  mz    = -c_110.z;
                float  ndl_c = saturate(dot(float3(-c_110.x, -c_110.y, -mz), n_base));
                float  om    = 1.0f - abs(-mz);
                float  om2   = om * om;
                float  fres  = mad(asfloat(0x3f7ae148u) * om, om2 * om2, asfloat(0x3ca3d70au));
                float  w_ca  = (asfloat(0x3ea2f983u) * caust_sun) * ndl_c * fres;
                acc_diff = mad((c_054 * c_12c) * tr_1d, w_ca, acc_diff);
            }
        }
    }

    // Multiply deferred loop-invariant `alb_lut / pi` into `acc_sss_raw`
    float3 acc_sss;
    {
        float lut_z  = max(0.0f, 15.0f * alb_blurred.z);
        float lut_z0 = floor(lut_z);
        float lut_zf = frac(lut_z);
        float lut_u  = mad(alb_blurred.x, asfloat(0x3d700000u), asfloat(0x3b000000u));
        float lut_v  = mad(alb_blurred.y, asfloat(0x3f700000u), asfloat(0x3d000000u));
        Texture2D<float4> tex_ba0 = open_tex2d_f(t0, 0x0ba0u);
        float3 lut_c0  = tex_ba0.SampleLevel(s1, float2(mad(asfloat(0x3d800000u), lut_z0, lut_u), lut_v), 0.0f).xyz;
        float3 lut_c1  = tex_ba0.SampleLevel(s1, float2(mad(asfloat(0x3d800000u), lut_z0 + 1.0f, lut_u), lut_v), 0.0f).xyz;
        float3 alb_lut = asfloat(0x3ea2f983u) * mad(lut_zf, lut_c1 - lut_c0, lut_c0);
        acc_sss = acc_sss_raw * alb_lut;
    }

    // Indirect Lighting (Base DFG + Optional Coat DFG + Dual-Lobe Specular IBL)
    float  ndv_base = max(asfloat(0x38d1b717u), abs(-dot(view_i, n_base)));
    float2 c_2a0    = asfloat(b_t0_2a0.Load2(raw_addr(sh_t0_2a0, 0x00u)));
    float2 uv_scr   = c_screen.zw * float2(fpx_c, fpy_c);
    float  f90      = saturate(16.5f * (f0.x + f0.y + f0.z));
    Texture2D<float4> tex_dfg = open_tex2d_f(t0, 0x1080u);
    float2 dfg      = tex_dfg.SampleLevel(s1, float2(ndv_base, rough_dfg), 0.0f).xy;
    float3 ibl_diff_raw = open_tex2d_f(t0, 0x0fc0u).SampleLevel(s0, uv_scr, 0.0f).xyz;

    float3 f_env  = mad(dfg.x, f90 - f0, dfg.y * f0);
    float  ms_inv = rcp(dfg.y) - 1.0f;
    float3 f_ms   = mad(ms_inv, f0, 1.0f) * f_env;
    float3 kd_env = 1.0f - f_env;

    bool ibl_coat_sel3 = ((misc_flags >> 22u) & 1u) != 0u;
    Texture2D<float4> tex_720 = open_tex2d_f(t0, 0x0720u);
    Texture2D<float4> tex_640 = open_tex2d_f(t0, 0x0640u);
    float3 ibl_spec_raw = (!ibl_coat_sel3)
        ? tex_720.SampleLevel(s4, uv_scr, 0.0f).xyz
        : tex_640.SampleLevel(s4, uv_scr, 0.0f).xyz;
    float3 ibl_s_sc = c_2a0.x * ibl_spec_raw;
    float  ibl_s_lm = mad(asfloat(0x3d93a92au), ibl_s_sc.z, mad(asfloat(0x3e59999au), ibl_s_sc.x, asfloat(0x3f372474u) * ibl_s_sc.y));
    float3 ibl_s_ds = mad(desat_w, ibl_s_lm - ibl_s_sc, ibl_s_sc);

    float3 ind_diff = c_2a0.x * (kd_env * ibl_diff_raw);
    float3 ind_spec = f_ms * ibl_s_ds;

    if (coat_w > 0.0f) {
        float  ndv_coat = clamp(abs(-dot(view_i, n_coat)), asfloat(0x38d1b717u), 1.0f);
        float2 dfg_c    = tex_dfg.SampleLevel(s1, float2(ndv_coat, rough_coat), 0.0f).xy;
        float  coat_env = mad(asfloat(0x3f7ae148u), dfg_c.x, asfloat(0x3ca3d70au) * dfg_c.y) * coat_w;
        float  om_ce    = 1.0f - coat_env;
        float3 ct_raw   = ibl_coat_sel3
            ? tex_720.SampleLevel(s4, uv_scr, 0.0f).xyz
            : tex_640.SampleLevel(s4, uv_scr, 0.0f).xyz;
        float3 ct_sc = c_2a0.x * ct_raw;
        float  ct_lm = mad(asfloat(0x3d93a92au), ct_sc.z, mad(asfloat(0x3e59999au), ct_sc.x, asfloat(0x3f372474u) * ct_sc.y));
        float3 ct_ds = mad(desat_w, ct_lm - ct_sc, ct_sc);
        ind_diff *= om_ce;
        ind_spec  = mad(ct_ds, coat_env, ind_spec * om_ce);
    }

    // Shared per-object inst/w4 lookup for Rim & Selection Pulse
    uint obj_id   = (misc_flags >> 2u) & 0xffffu;
    uint g_6c0_7  = (misc_flags >> 18u) & 7u;
    uint rim_flag = (misc_flags >> 1u) & 1u;
    uint obj_inst = 0u;
    uint obj_w4   = 0u;
    if (obj_id != 0xffffu) {
        uint sh_540, sh_0e0;
        ByteAddressBuffer b_540 = open_raw(t0, 0x0540u, sh_540);
        ByteAddressBuffer b_0e0 = open_raw(t0, 0x00e0u, sh_0e0);
        obj_inst  = b_540.Load(raw_addr(sh_540, obj_id * 48u + 12u)) >> 16u;
        obj_w4    = b_0e0.Load(raw_addr(sh_0e0, obj_inst * 32u + 4u));
        rim_flag |= ((obj_w4 >> 1u) & 1u);
    }
    if (rim_flag != 0u) {
        uint sh_580;
        ByteAddressBuffer b_580 = open_raw(t0, 0x0580u, sh_580);
        float4 p90 = asfloat(b_580.Load4(raw_addr(sh_580, 0x90u)));
        float4 pa4 = asfloat(b_580.Load4(raw_addr(sh_580, 0xa4u)));
        float  p18 = asfloat(b_580.Load(raw_addr(sh_580, 0x18u)));
        float3 p00 = asfloat(b_580.Load3(raw_addr(sh_580, 0x00u)));
        float  r_d = mad(p90.z - p90.y, saturate(lin_d * rcp(p90.x)), p90.y);
        float  r_f = mad(pa4.y - pa4.x, exp2(mul_zs(p90.w, log2(saturate(1.0f - ndv_base)))), pa4.x);
        float3 r_c = p00 * (p18 * ((saturate(pa4.z + n_base.z) * r_d) * r_f));
        ind_diff = mad(r_c, ind_diff, ind_diff);
        ind_spec = mad(r_c, ind_spec, ind_spec);
    }

    // Apply ao_factor to indirect diffuse (ao_factor) & specular (ao_factor^0.25)
    float3 ind_diff_ao = ind_diff * ao_factor;
    float3 tot_diff = mad(ind_diff_ao, caust_ibl, mad(ind_diff, ao_factor, acc_diff));
    float3 tot_spec = mad(exp2(0.25f * log2(ao_factor)), ind_spec, acc_spec);

    // Bent-Normal Specular Cone Occlusion (uses rough_r0)
    uint sh_t0_2c0;
    ByteAddressBuffer b_t0_2c0 = open_raw(t0, 0x02c0u, sh_t0_2c0);
    float bn_str = asfloat(b_t0_2c0.Load(raw_addr(sh_t0_2c0, 0x228u)));
    if (bn_str > 0.0f && g_6c0_7 != 6u) {
        uint2 bn_dims = b_t0_1640.Load2(raw_addr(sh_t0_1640, 0x210u));
        uint  bx = (uint)((float)bn_dims.x * uv_scr.x);
        uint  by = (uint)((float)bn_dims.y * uv_scr.y);
        float3 bn_v  = mad(open_tex2d_f(t0, 0x10c0u).Load(int3(bx, by, 0)).xyz, 2.0f, -1.0f);
        float  bn_l2 = dot(bn_v, bn_v);
        float  bn_l  = saturate(sqrt(bn_l2));
        if (bn_l < 1.0f) {
            float3 refl_v = view_i - (2.0f * dot(view_i, n_base)) * n_base;
            float3 bn_dir = bn_v * rsqrt(bn_l2);
            float3 bn_mix = normalize(mad(n_base - bn_dir, bn_l, bn_dir));
            float  cos_a  = dot(bn_mix, refl_v) * rcp(max(asfloat(0x38d1b717u), bn_l));
            float  r_c    = max(0.1f, rough_r0);
            float  ang_d  = abs(r_c - bn_l);
            float  den_a  = mad(asfloat(0x40490fdbu), r_c + bn_l, -(asfloat(0x40490fdbu) * ang_d));
            float  cone_c = mad(mad(cos_a * cos_a, asfloat(0xbf32b8b7u), asfloat(0xbf5f66e8u)), cos_a,
                                mad(ang_d, asfloat(0xc0490fdbu), asfloat(0x3fc90fdbu)));
            float  occ_0  = saturate(mad(-cone_c, rcp(den_a), 1.0f));
            float4 p44    = asfloat(b_t0_1640.Load4(raw_addr(sh_t0_1640, 0x44u)));
            float  occ_s  = saturate(mul_zs(rcp_pos_inf(p44.z - p44.y), occ_0 - p44.y));
            float  occ_w  = max(0.0f, mad(-p44.x, rough_r0, bn_str));
            float  occ    = mad(occ_w, occ_s - 1.0f, 1.0f);
            tot_spec *= occ;
        }
    }

    tot_spec += acc_sss;

    // Interactive Object Selection Pulse Highlight
    if (obj_id != 0xffffu) {
        float p_m = (1.0f - asfloat(b_t0_1640.Load(raw_addr(sh_t0_1640, 0x1ecu)))) * (asfloat(0x3b808081u) * (float)(obj_w4 >> 24u));
        if (asuint(p_m) != 0u) {
            uint sh_0e0, sh_t0_300;
            ByteAddressBuffer b_0e0    = open_raw(t0, 0x00e0u, sh_0e0);
            ByteAddressBuffer b_t0_300 = open_raw(t0, 0x0300u, sh_t0_300);
            float  p_ph  = asfloat(b_0e0.Load(raw_addr(sh_0e0, obj_inst * 32u + 20u)));
            uint   p_ci  = (((obj_w4 >> 2u) & 14u) + 14u) * 16u;
            float3 p_col = asfloat(b_t0_1640.Load3(raw_addr(sh_t0_1640, p_ci)));
            float  t_608 = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x608u)));
            float4 pb0   = asfloat(b_t0_1640.Load4(raw_addr(sh_t0_1640, 0xb0u)));
            float4 pd0   = asfloat(b_t0_1640.Load4(raw_addr(sh_t0_1640, 0xd0u)));
            float  phase = (pos_w.x + p_ph) + pb0.x * t_608;
            float  s_val = abs(sin(asfloat(0x40c90fdbu) * (phase * 0.15915494f - trunc(phase * 0.15915494f))));
            float  wave  = s_val * rcp(max(asfloat(0x3c23d70au), mad(s_val, 1.0f - pd0.z, pd0.z)));
            float  fd    = mad(pd0.x, lin_d, pd0.y);
            float  fd_s  = saturate((fd * fd) * mad(-2.0f, fd, 3.0f));
            float  d_lum = max(0.2f, mad(asfloat(0x3d93a92au), tot_diff.z, mad(asfloat(0x3e59999au), tot_diff.x, asfloat(0x3f372474u) * tot_diff.y)));
            tot_spec = mad((p_col * p_m) * (wave * fd_s * pb0.w), d_lum, tot_spec);
        }
    }

    // SSS split mode & diffuse albedo multiplier (deferred from Phase 1)
    uint sss_mat = (misc_flags >> 24u) & 127u;
    bool is_sss_split = (sss_mat != 0u);
    float3 diff_mul = float3(1.0f, 1.0f, 1.0f);
    if (is_sss_split) {
        uint sh_5a0;
        ByteAddressBuffer b_5a0 = open_raw(t0, 0x05a0u, sh_5a0);
        uint sss_mode = b_5a0.Load(raw_addr(sh_5a0, sss_mat * 48u + 32u));
        if (sss_mode == 2u) {
            diff_mul = sqrt(alb_blurred);
        } else if (sss_mode != 1u) {
            diff_mul = alb_blurred;
        }
    }

    // Final Desaturation, Exposure & MRT0 (RGBA16F) + MRT1 (30-bit 3x10F + 2-bit split flag) Pack
    float3 d_sc  = tot_diff * diff_mul;
    float  dlum  = mad(asfloat(0x3d93a92au), d_sc.z, mad(asfloat(0x3e59999au), d_sc.x, asfloat(0x3f372474u) * d_sc.y));
    float3 d_ds  = mad(desat_w, dlum - d_sc, d_sc) * c_2a0.y;
    float3 s_sc  = tot_spec * c_2a0.y;

    float  c_040 = asfloat(b_t0_1640.Load(raw_addr(sh_t0_1640, 0x40u)));
    float3 out_c = is_sss_split ? s_sc : mad(d_ds, alb_blurred, s_sc);
    float3 lum_c = mad(c_040, d_ds, s_sc);
    float  out_a = mad(asfloat(0x3d93a92au), lum_c.z, mad(asfloat(0x3e59999au), lum_c.x, asfloat(0x3f372474u) * lum_c.y));

    uint hr = f32_to_f16_rtne(min(65504.0f, d_ds.x));
    uint hg = f32_to_f16_rtne(min(65504.0f, d_ds.y));
    uint hb = f32_to_f16_rtne(min(65504.0f, d_ds.z));
    uint pk = ((hr << 17u) & 0xffc00000u)
            | ((hg << 7u)  & 0x003ff000u)
            | ((hb >> 3u)  & 0x00000ffcu)
            | (is_sss_split ? 1u : 0u);

    PSOut o;
    o.rt0 = float4(out_c, out_a);
    o.rt1 = pk;
    return o;
}
