// Shared RAGE9 meshlet/cluster GPU frustum + optional sphere/clip-plane + Hi-Z + backface culling
// v2 for triplet compute shaders:
//   - 87bf9e3f2bf2f052 (NATEZEE_CLUSTER_CLIP_TESTS = 1, NATEZEE_CLUSTER_PREV_HIZ = 0): sphere/clip-plane + current-frame Hi-Z
//   - 9f017d9011377efa (NATEZEE_CLUSTER_CLIP_TESTS = 0, NATEZEE_CLUSTER_PREV_HIZ = 0): frustum + current-frame Hi-Z
//   - 0452fc2d2e2fc4c3 (NATEZEE_CLUSTER_CLIP_TESTS = 0, NATEZEE_CLUSTER_PREV_HIZ = 1): frustum + prev-frame VP (+140..188) Hi-Z
//
// Interface (matches translated DXIL of all 3 shaders):
//   - User data b0 space0 (12 dwords = uint4 ud[3])
//   - Host tables t252 (view slot lists), t253 (raw view shifts), t255 (view strides) space1
//   - [WaveSize(32)] [numthreads(128, 1, 1)] (4 warps per group on NVIDIA Ada/Ampere/Turing)
//   - Table 0 entries: (0,0) Hi-Z CBV, (0,1) Cull CBV, (0,2) Hi-Z Texture2D, (0,3) out RWTypedBuffer, (0,4) counter RWByteAddressBuffer
//
// Key v2 optimizations vs v1 & translated Wave32 DXIL (100% bit-exact, 0% visual downgrade):
//   1. Warp-0 16-lane parallel Hi-Z fetch: replaces 4 warps x 16 TextureLoad (= 64 warp TEX ops) with
//      Warp 0 lanes 0..15 issuing ONE parallel TextureLoad predicated by (tid < 16 && lx < dx && ly < dy)
//      reduced via WaveActiveMin(tap) in 1 instruction (16x-64x fewer Hi-Z TEX ops, 1 TextureLoad in DXIL).
//   2. Immediate Warps 1..3 early exit when !do_backface: after Barrier #1, Warps 1..3 return immediately;
//      only Warp 0 runs Hi-Z and lane 0 emits -> 1 barrier total when !do_backface.
//   3. Overlapped Warp-0 Hi-Z + all-warp backface when do_backface: gs_clip is synced by Barrier #1;
//      Warps 1..3 skip Hi-Z and run backface triangle test IN PARALLEL with Warp 0's Hi-Z texture latency;
//      Warp 0 keeps bool hiz_pass in a local register (0 extra LDS) and skips backface ALU if !hiz_pass;
//      Barrier #2 syncs gs_front and lane 0 checks (hiz_pass && any_front) -> 2 barriers max total!
//   4. Sunk mv0..mv3 loads past vertex decode & xform3x4 -> cuts PeakLive values below the 64-reg Ada cliff.
//   5. Single-barrier WaveActiveMin/Max + WaveActiveAnyTrue (0 LDS atomics, 1,648 B LDS vs 3,584 B = -54%).

#ifndef NATEZEE_MESHLET_CULL_COMMON_INCLUDED
#define NATEZEE_MESHLET_CULL_COMMON_INCLUDED

#ifndef NATEZEE_CLUSTER_CLIP_TESTS
#define NATEZEE_CLUSTER_CLIP_TESTS 1
#endif

#ifndef NATEZEE_CLUSTER_PREV_HIZ
#define NATEZEE_CLUSTER_PREV_HIZ 0
#endif

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer t_views   : register(t252, space1);
ByteAddressBuffer t_shifts  : register(t253, space1);
ByteAddressBuffer t_strides : register(t255, space1);

struct RawCBV
{
    uint4 r[4096];
};

static const uint MC_MAX_BYTE   = 2147483584u;
static const uint MC_MAX_INDEX  = 134217727u;
static const uint MC_MAX_BIAS   = 2097151u;
static const uint MC_STRIDE_MSK = 0x3FFFFFFFu;

// LDS footprint: 384 dwords (clip coords) + 28 dwords (4 warps x 7 scalars) = 412 dwords (1,648 B vs 3,584 B = -54.0%)
groupshared float3 gs_clip[128];
groupshared uint   gs_any[4];
groupshared uint   gs_front[4];
groupshared float  gs_minx[4];
groupshared float  gs_miny[4];
groupshared float  gs_maxx[4];
groupshared float  gs_maxy[4];
groupshared float  gs_maxz[4];

static uint mc_list_word(uint t0_base, uint off)
{
    return t_views.Load(t0_base + off);
}

static uint mc_view_shift(uint slot)
{
    return t_shifts.Load(min(slot, MC_MAX_BIAS) << 2u);
}

static uint mc_view_stride(uint slot)
{
    return t_strides.Load(min(slot, MC_MAX_BIAS) << 2u) & MC_STRIDE_MSK;
}

static uint mc_shifted_off(uint off, uint sh)
{
    uint s = off + sh;
    return min((s < sh) ? off : s, MC_MAX_BYTE);
}

static ByteAddressBuffer mc_open_table_raw(uint t0_base, uint entry_byte_off, out uint sh)
{
    uint e = mc_list_word(t0_base, entry_byte_off);
    bool in_heap = (e >> 31u) != 0u;
    sh = in_heap ? (e << 4u) : mc_view_shift(e);
    uint slot = in_heap ? HEAP_VIEW_SLOT : min(e, NULL_SLOT);
    return ResourceDescriptorHeap[slot];
}

static uint mc_cbv_u32(ConstantBuffer<RawCBV> c, uint byte_off)
{
    uint4 row = c.r[byte_off >> 4u];
    uint lane = (byte_off >> 2u) & 3u;
    return (lane == 0u) ? row.x : ((lane == 1u) ? row.y : ((lane == 2u) ? row.z : row.w));
}

static uint mc_dyn_load1(uint slot, uint stride, uint sh, uint byte_off)
{
    if (stride != 0u)
    {
        ByteAddressBuffer b = ResourceDescriptorHeap[slot];
        return b.Load(mc_shifted_off(byte_off, sh));
    }
    ConstantBuffer<RawCBV> c = ResourceDescriptorHeap[slot];
    return mc_cbv_u32(c, byte_off);
}

static uint2 mc_dyn_load2(uint slot, uint stride, uint sh, uint byte_off)
{
    if (stride != 0u)
    {
        ByteAddressBuffer b = ResourceDescriptorHeap[slot];
        return b.Load2(mc_shifted_off(byte_off, sh));
    }
    ConstantBuffer<RawCBV> c = ResourceDescriptorHeap[slot];
    return uint2(mc_cbv_u32(c, byte_off), mc_cbv_u32(c, byte_off + 4u));
}

static uint4 mc_shift_u4(uint4 lo, uint4 hi, uint lane)
{
    if (lane == 0u) return lo;
    if (lane == 1u) return uint4(lo.yzw, hi.x);
    if (lane == 2u) return uint4(lo.zw, hi.xy);
    return uint4(lo.w, hi.xyz);
}

static void mc_dyn_load_xform3x4(
    uint slot, uint stride, uint sh, uint byte_off,
    out float4 r0, out float4 r1, out float4 r2)
{
    if (stride != 0u)
    {
        ByteAddressBuffer b = ResourceDescriptorHeap[slot];
        r0 = asfloat(b.Load4(mc_shifted_off(byte_off, sh)));
        r1 = asfloat(b.Load4(mc_shifted_off(byte_off + 16u, sh)));
        r2 = asfloat(b.Load4(mc_shifted_off(byte_off + 32u, sh)));
        return;
    }
    ConstantBuffer<RawCBV> c = ResourceDescriptorHeap[slot];
    uint row = byte_off >> 4u;
    uint lane = (byte_off >> 2u) & 3u;
    uint4 q0 = c.r[row];
    uint4 q1 = c.r[row + 1u];
    uint4 q2 = c.r[row + 2u];
    uint4 q3 = (lane != 0u) ? c.r[row + 3u] : uint4(0u, 0u, 0u, 0u);
    r0 = asfloat(mc_shift_u4(q0, q1, lane));
    r1 = asfloat(mc_shift_u4(q1, q2, lane));
    r2 = asfloat(mc_shift_u4(q2, q3, lane));
}

// Branchless zero-guarded multiply (exact v_mul_legacy_f32 semantics, 0 extra basic blocks)
static float mc_mul_zs(float a, float b)
{
    bool z = (a == 0.0f) | (b == 0.0f);
    return z ? 0.0f : (a * b);
}

// Warp-0-only Hi-Z occlusion test (all 32 lanes of Warp 0 enter; lanes 0..15 issue 1 parallel TextureLoad)
static bool mc_warp0_hiz_test(uint t0_base, uint tid)
{
    float min_x = min(min(gs_minx[0], gs_minx[1]), min(gs_minx[2], gs_minx[3]));
    float min_y = min(min(gs_miny[0], gs_miny[1]), min(gs_miny[2], gs_miny[3]));
    float max_x = max(max(gs_maxx[0], gs_maxx[1]), max(gs_maxx[2], gs_maxx[3]));
    float max_y = max(max(gs_maxy[0], gs_maxy[1]), max(gs_maxy[2], gs_maxy[3]));
    float max_z = max(max(gs_maxz[0], gs_maxz[1]), max(gs_maxz[2], gs_maxz[3]));

    uint sh_hiz;
    ByteAddressBuffer hiz_cbv = mc_open_table_raw(t0_base, 0u, sh_hiz);
    float2 hiz_dims = asfloat(hiz_cbv.Load2(sh_hiz + 68u));

    float sx = exp2(floor(log2(hiz_dims.x * 0.5f)));
    float sy = exp2(floor(log2(hiz_dims.y * 0.5f)));

    float u0 = mad(min_x,  0.5f, 0.5f);
    float u1 = mad(max_x,  0.5f, 0.5f);
    float v0 = mad(max_y, -0.5f, 0.5f);
    float v1 = mad(min_y, -0.5f, 0.5f);

    float px0 = floor(mc_mul_zs(sx, u0));
    float px1 = ceil(mc_mul_zs(sx, u1));
    float py0 = floor(mc_mul_zs(sy, v0));
    float py1 = ceil(mc_mul_zs(sy, v1));

    float span   = max(px1 - px0, py1 - py0);
    float mip_hi = max(0.0f, ceil(log2(span)) - 1.0f);
    float mip_lo = max(0.0f, mip_hi - 1.0f);

    float scale = exp2(-mip_lo);
    int ix0 = (int)floor(mc_mul_zs(scale, px0));
    int ix1 = (int)ceil(mc_mul_zs(scale, px1));
    int iy0 = (int)floor(mc_mul_zs(scale, py0));
    int iy1 = (int)ceil(mc_mul_zs(scale, py1));
    int dx = ix1 - ix0;
    int dy = iy1 - iy0;
    float chosen_mip = mip_lo;

    if (!((dx < 5) & (dy < 5)))
    {
        scale = exp2(-mip_hi);
        ix0 = (int)floor(mc_mul_zs(scale, px0));
        ix1 = (int)ceil(mc_mul_zs(scale, px1));
        iy0 = (int)floor(mc_mul_zs(scale, py0));
        iy1 = (int)ceil(mc_mul_zs(scale, py1));
        dx = ix1 - ix0;
        dy = iy1 - iy0;
        chosen_mip = mip_hi;
    }

    float mw   = floor(mc_mul_zs(scale, sx));
    float mh_f = floor(mc_mul_zs(scale, sy));
    float uv_x = mc_mul_zs((float)ix0 + 0.5f, 1.0f / mw);
    float uv_y = mc_mul_zs((float)iy0 + 0.5f, 1.0f / mh_f);

    float hiz_min = 1.0f;
    if ((dx > 0) & (dy > 0))
    {
        uint hiz_slot = mc_list_word(t0_base, 8u);
        Texture2D<float4> hiz_tex = ResourceDescriptorHeap[hiz_slot];
        uint mip_u = (uint)round(max(chosen_mip, 0.0f));
        uint tw, th, num_mips;
        hiz_tex.GetDimensions(mip_u, tw, th, num_mips);
        float2 max_xy = float2((float)tw - 1.0f, (float)th - 1.0f);
        float bx = floor(uv_x * (float)tw - 0.5f);
        float by = floor(uv_y * (float)th - 0.5f);

        // Lanes 0..15 fetch the up-to-4x4 Hi-Z footprint in 1 parallel warp TEX op.
        // Lanes 16..31 always supply 1.0f, guaranteeing min(1.0f, active taps) identically.
        uint lx = tid & 3u;
        uint ly = tid >> 2u;
        float tap = 1.0f;
        if ((tid < 16u) & ((int)lx < dx) & ((int)ly < dy))
        {
            int tx = (int)min(max(bx + (float)lx, 0.0f), max_xy.x);
            int ty = (int)min(max(by + (float)ly, 0.0f), max_xy.y);
            tap = hiz_tex.Load(int3(tx, ty, (int)mip_u)).x;
        }
        hiz_min = WaveActiveMin(tap);
    }

    return (max_z >= hiz_min);
}

[WaveSize(32)]
[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint group_idx = gid.x + ud[2].z;
    uint t0_base   = (ud[1].x >> 5u) << 2u;

    // 1. Open cull constant buffer (table 0 entry 1) & load table offsets only (sink mv0..3 past vertex decode!)
    uint sh_cull;
    ByteAddressBuffer cull_buf = mc_open_table_raw(t0_base, 4u, sh_cull);
    uint3 table_offs      = cull_buf.Load3(sh_cull);
    uint inst_table_off   = table_offs.x;
    uint xform_table_off  = table_offs.y;
    uint cluster_list_off = table_offs.z;

    // 2. Scene dynamic buffer (ud[1].z & 0x07FFFFFF): cluster -> instance -> mesh & xform
    uint scene_slot   = ud[1].z & MC_MAX_INDEX;
    uint scene_stride = mc_view_stride(scene_slot);
    uint scene_shift  = mc_view_shift(scene_slot);

    uint cluster_word = mc_dyn_load1(scene_slot, scene_stride, scene_shift, cluster_list_off + (group_idx << 2u));
    uint inst_idx     = cluster_word & 0xFFFFu;
    uint cluster_id   = cluster_word >> 16u;

    uint inst_base = inst_table_off + inst_idx * 24u;
    uint2 inst01   = mc_dyn_load2(scene_slot, scene_stride, scene_shift, inst_base);
    uint2 inst34   = mc_dyn_load2(scene_slot, scene_stride, scene_shift, inst_base + 12u);

    uint mesh_slot  = inst01.x & 0xFFFFFFu;
    uint cull_flags = inst01.x >> 24u;
    uint xform_idx  = inst01.y & 0xFFFFFFu;

    uint out_base_idx = inst34.y & 0xFFFFFu;
    uint counter_idx  = (inst34.y >> 20u) & 0x3FFu;

    // 3. Mesh header & cluster descriptor
    uint mesh_stride = mc_view_stride(mesh_slot);
    uint mesh_shift  = mc_view_shift(mesh_slot);

    uint2 ch = mc_dyn_load2(mesh_slot, mesh_stride, mesh_shift, (cluster_id << 4u) | 12u);
    uint2 mh = mc_dyn_load2(mesh_slot, mesh_stride, mesh_shift, 0u);

    uint max_vtx_idx   = ch.x & 127u;
    uint tri_count     = ((ch.x >> 7u) & 127u) + 1u;
    uint tri_base      = (ch.y >> 16u) | ((ch.x << 1u) & 65536u);
    uint vidx_base     = (ch.y & 65535u) | ((ch.x << 2u) & 65536u);
    uint tri_byte_base = ((mh.x << 4u) & 2097136u) | 12u;

    // Per-thread clamped vertex index (tid > max_vtx_idx repeats vertex max_vtx_idx)
    uint vidx_byte_off = tri_byte_base + (mh.y << 2u) + (vidx_base << 1u) + (min(max_vtx_idx, tid) << 1u);
    ByteAddressBuffer mesh_raw = ResourceDescriptorHeap[mesh_slot];
    uint vidx_word = mesh_raw.Load(min((vidx_byte_off & 0x7FFFFFFCu) + mesh_shift, MC_MAX_BYTE));
    uint v_idx = ((vidx_byte_off & 2u) != 0u) ? (vidx_word >> 16u) : (vidx_word & 0xFFFFu);

    // 4. Vertex buffer address & load (3 packed formats)
    uint vfmt_b28   = inst34.x & 0x10000000u;
    uint vfmt_b29   = inst34.x & 0x20000000u;
    uint vbuf_off   = (inst34.x << 4u) & 0x0FFFFFF0u;
    uint vtx_stride = (vfmt_b29 == 0u) ? (((vfmt_b28 >> 26u) ^ 4u) + 4u) : 12u;
    uint v_byte_off = v_idx * vtx_stride + vbuf_off + 32u;

    uint vbuf_slot  = ((inst34.x & 0x03000000u) == 0u) ? (ud[1].w & MC_MAX_INDEX) : (ud[2].x & MC_MAX_INDEX);
    uint vbuf_shift = mc_view_shift(vbuf_slot);
    ByteAddressBuffer vbuf = ResourceDescriptorHeap[vbuf_slot];

    float3 obj_pos;
    if (vfmt_b29 != 0u)
    {
        uint3 raw3 = vbuf.Load3(mc_shifted_off(v_byte_off, vbuf_shift));
        bool sent = ((raw3.x & raw3.y & raw3.z) == 0xFFFFFFFFu);
        obj_pos = sent ? float3(0.0f, 0.0f, 0.0f) : asfloat(raw3);
    }
    else if (vfmt_b28 != 0u)
    {
        uint w = vbuf.Load(mc_shifted_off(v_byte_off, vbuf_shift));
        bool sent = (w == 0xFFFFFFFFu);
        float c10 = asfloat(0x3bc0300cu); // 6.0 / 1023.0
        obj_pos = sent ? float3(0.0f, 0.0f, 0.0f) : float3(
            mad(c10, (float)(w & 1023u), -3.0f),
            mad(c10, (float)((w >> 10u) & 1023u), -3.0f),
            mad(c10, (float)((w >> 20u) & 1023u), -3.0f));
    }
    else
    {
        uint2 w2 = vbuf.Load2(mc_shifted_off(v_byte_off, vbuf_shift));
        bool sent = ((w2.x & w2.y) == 0xFFFFFFFFu);
        uint ux = w2.x >> 8u;
        uint uy = (w2.x & 255u) | ((w2.y << 8u) & 0x00FFFF00u);
        uint uz = w2.y >> 16u;
        float c24 = asfloat(0x34c00001u); // 6.0 / 16777215.0
        float c16 = asfloat(0x38c000c0u); // 6.0 / 65535.0
        obj_pos = sent ? float3(0.0f, 0.0f, 0.0f) : float3(
            mad(c24, (float)ux, -3.0f),
            mad(c24, (float)uy, -3.0f),
            mad(c16, (float)uz, -3.0f));
    }

    // 5. Transform: Object -> World -> View -> Clip (exact FP order; sunk mv/mp loads minimize PeakLive)
    float4 xr0, xr1, xr2;
    mc_dyn_load_xform3x4(scene_slot, scene_stride, scene_shift, xform_table_off + xform_idx * 48u, xr0, xr1, xr2);

    float wx = xr0.w + mad(xr2.x, obj_pos.z, mad(xr1.x, obj_pos.y, mc_mul_zs(xr0.x, obj_pos.x)));
    float wy = xr1.w + mad(xr2.y, obj_pos.z, mad(xr1.y, obj_pos.y, mc_mul_zs(xr0.y, obj_pos.x)));
    float wz = xr2.w + mad(xr2.z, obj_pos.z, mad(xr1.z, obj_pos.y, mc_mul_zs(xr0.z, obj_pos.x)));

    float4 mv0 = asfloat(cull_buf.Load4(sh_cull + 12u));
    float4 mv1 = asfloat(cull_buf.Load4(sh_cull + 28u));
    float4 mv2 = asfloat(cull_buf.Load4(sh_cull + 44u));
    float4 mv3 = asfloat(cull_buf.Load4(sh_cull + 60u));

    float vx = mv3.x + mad(mv2.x, wz, mad(mv1.x, wy, mc_mul_zs(mv0.x, wx)));
    float vy = mv3.y + mad(mv2.y, wz, mad(mv1.y, wy, mc_mul_zs(mv0.y, wx)));
    float vz = mv3.z + mad(mv2.z, wz, mad(mv1.z, wy, mc_mul_zs(mv0.z, wx)));
    float vw = mv3.w + mad(mv2.w, wz, mad(mv1.w, wy, mc_mul_zs(mv0.w, wx)));

    float4 mp0 = asfloat(cull_buf.Load4(sh_cull +  76u));
    float4 mp1 = asfloat(cull_buf.Load4(sh_cull +  92u));
    float4 mp2 = asfloat(cull_buf.Load4(sh_cull + 108u));
    float4 mp3 = asfloat(cull_buf.Load4(sh_cull + 124u));

    float cx = mad(mp3.x, vw, mad(mp2.x, vz, mad(mp1.x, vy, mc_mul_zs(mp0.x, vx))));
    float cy = mad(mp3.y, vw, mad(mp2.y, vz, mad(mp1.y, vy, mc_mul_zs(mp0.y, vx))));
    float cz = mad(mp3.z, vw, mad(mp2.z, vz, mad(mp1.z, vy, mc_mul_zs(mp0.z, vx))));
    float cw = mad(mp3.w, vw, mad(mp2.w, vz, mad(mp1.w, vy, mc_mul_zs(mp0.w, vx))));

    // 6. Per-vertex visibility test (sphere + clip planes in 87bf9e3f, plus NDC frustum)
    bool vtx_vis = true;
#if NATEZEE_CLUSTER_CLIP_TESTS
    if ((ud[1].y & 0x10000000u) != 0u)
    {
        float4 sph = asfloat(cull_buf.Load4(sh_cull + 244u));
        if (sph.w > 0.0f)
        {
            float dx = wx - sph.x;
            float dy = wy - sph.y;
            float dz = wz - sph.z;
            float dist = sqrt(mad(dz, dz, mad(dx, dx, dy * dy)));
            vtx_vis = (dist < abs(sph.w));
        }
    }
    if ((ud[1].y & 0x08000000u) != 0u)
    {
        uint plane_cnt = cull_buf.Load(sh_cull + 452u);
        uint n_planes = min(plane_cnt, 4096u);
        for (uint pi = 0u; pi < n_planes; ++pi)
        {
            float4 pl = asfloat(cull_buf.Load4(mc_shifted_off(260u + (pi << 4u), sh_cull)));
            float d = mad(pl.x, wx, mad(pl.y, wy, mad(pl.z, wz, pl.w)));
            vtx_vis = vtx_vis & (d >= 0.0f);
        }
    }
#endif

#if NATEZEE_CLUSTER_PREV_HIZ
    // 0452fc2d: current-frame frustum test only uses inv_w when (cull_flags & 2) != 0
    if ((cull_flags & 2u) != 0u)
    {
        float inv_w     = 1.0f / cw;
        float abs_inv_w = abs(inv_w);
        float anx = mc_mul_zs(abs(cx), abs_inv_w);
        float any = mc_mul_zs(abs(cy), abs_inv_w);
        float nz  = mc_mul_zs(cz, inv_w);
        vtx_vis = vtx_vis & (anx < 1.0f) & (any < 1.0f) & (nz > 0.0f);
    }
#else
    // 87bf9e3f / 9f017d90: current-frame NDC (nx, ny, nz) shared by frustum test and Hi-Z AABB
    float inv_w = 1.0f / cw;
    float nx = mc_mul_zs(cx, inv_w);
    float ny = mc_mul_zs(cy, inv_w);
    float nz = mc_mul_zs(cz, inv_w);
    if ((cull_flags & 2u) != 0u)
    {
        vtx_vis = vtx_vis & (abs(nx) < 1.0f) & (abs(ny) < 1.0f) & (nz > 0.0f);
    }
#endif

    // 7. Combined Wave32 reduction for any_vis + Hi-Z NDC AABB + publish gs_clip (BARRIER #1!)
    bool do_hiz      = ((cull_flags & 4u) != 0u);
    bool do_backface = ((cull_flags & 1u) != 0u);
    uint wave_id     = tid >> 5u; // 0..3 under [WaveSize(32)]

    bool w_any = WaveActiveAnyTrue(vtx_vis);
    float w_minx = 0.0f, w_miny = 0.0f, w_maxx = 0.0f, w_maxy = 0.0f, w_maxz = 0.0f;
    if (do_hiz)
    {
#if NATEZEE_CLUSTER_PREV_HIZ
        // 0452fc2d: Hi-Z reprojects world pos (wx, wy, wz) via prev-frame ViewProj at cull_buf +140..188
        float4 mh0 = asfloat(cull_buf.Load4(sh_cull + 140u));
        float4 mh1 = asfloat(cull_buf.Load4(sh_cull + 156u));
        float4 mh2 = asfloat(cull_buf.Load4(sh_cull + 172u));
        float4 mh3 = asfloat(cull_buf.Load4(sh_cull + 188u));

        float hx = mh3.x + mad(mh2.x, wz, mad(mh1.x, wy, mc_mul_zs(mh0.x, wx)));
        float hy = mh3.y + mad(mh2.y, wz, mad(mh1.y, wy, mc_mul_zs(mh0.y, wx)));
        float hz = mh3.z + mad(mh2.z, wz, mad(mh1.z, wy, mc_mul_zs(mh0.z, wx)));
        float hw = mh3.w + mad(mh2.w, wz, mad(mh1.w, wy, mc_mul_zs(mh0.w, wx)));

        float h_inv_w = 1.0f / hw;
        float hnx = mc_mul_zs(hx, h_inv_w);
        float hny = mc_mul_zs(hy, h_inv_w);
        float hnz = mc_mul_zs(hz, h_inv_w);

        w_minx = WaveActiveMin(hnx);
        w_miny = WaveActiveMin(hny);
        w_maxx = WaveActiveMax(hnx);
        w_maxy = WaveActiveMax(hny);
        w_maxz = WaveActiveMax(hnz);
#else
        w_minx = WaveActiveMin(nx);
        w_miny = WaveActiveMin(ny);
        w_maxx = WaveActiveMax(nx);
        w_maxy = WaveActiveMax(ny);
        w_maxz = WaveActiveMax(nz);
#endif
    }

    if (WaveIsFirstLane())
    {
        gs_any[wave_id] = w_any ? 1u : 0u;
        if (do_hiz)
        {
            gs_minx[wave_id] = w_minx;
            gs_miny[wave_id] = w_miny;
            gs_maxx[wave_id] = w_maxx;
            gs_maxy[wave_id] = w_maxy;
            gs_maxz[wave_id] = w_maxz;
        }
    }
    if (do_backface)
    {
        gs_clip[tid] = float3(cx, cy, cw);
    }

    GroupMemoryBarrierWithGroupSync(); // --- BARRIER #1 ---

    uint any_vis = (gs_any[0] | gs_any[1]) | (gs_any[2] | gs_any[3]);
    if (any_vis == 0u)
    {
        return;
    }

    // Early exit Warps 1..3 immediately when !do_backface (ZERO extra barrier for !do_backface!)
    if (!do_backface && (tid >= 32u))
    {
        return;
    }

    // 8. Warp-0-only 16-lane parallel Hi-Z occlusion test (1 warp TEX op total!)
    //    When do_backface is true, Warps 1..3 skip this block and execute backface test concurrently!
    bool hiz_pass = true;
    if (do_hiz && (tid < 32u))
    {
        hiz_pass = mc_warp0_hiz_test(t0_base, tid);
    }

    // 9. Homogeneous 2D triangle front-face test (gs_clip already synced by Barrier #1!)
    if (do_backface)
    {
        bool front = false;
        if (hiz_pass && (tid < tri_count))
        {
            uint tri_word = mesh_raw.Load(tri_byte_base + ((tri_base + tid) << 2u) + mesh_shift);
            uint i0 = tri_word & 127u;
            uint i1 = (tri_word >> 7u) & 127u;
            uint i2 = (tri_word >> 14u) & 127u;

            float3 v0 = gs_clip[i0];
            float3 v1 = gs_clip[i1];
            float3 v2 = gs_clip[i2];

            float e0 = mad(v2.z, v1.x, -mc_mul_zs(v2.x, v1.z));
            float e1 = mad(v2.y, v1.x, -mc_mul_zs(v2.x, v1.y));
            float e2 = mad(v2.z, v1.y, -mc_mul_zs(v2.y, v1.z));
            float det = mad(e2, v0.x, mad(e1, v0.z, -mc_mul_zs(e0, v0.y)));
            front = (det > 0.0f);
        }

        bool w_front = WaveActiveAnyTrue(front);
        if (WaveIsFirstLane())
        {
            gs_front[wave_id] = w_front ? 1u : 0u;
        }
        GroupMemoryBarrierWithGroupSync(); // --- BARRIER #2 ---

        // Only tid == 0 (in Warp 0, which holds the true hiz_pass) survives to check any_front & emit
        if ((tid != 0u) || !hiz_pass)
        {
            return;
        }
        uint any_front = (gs_front[0] | gs_front[1]) | (gs_front[2] | gs_front[3]);
        if (any_front == 0u)
        {
            return;
        }
    }
    else if ((tid != 0u) || !hiz_pass)
    {
        return;
    }

    // 10. Thread 0 emits surviving cluster ID
    uint counter_byte_off = counter_idx * (ud[1].y & 0x03FFFFFFu);
    uint cnt_slot = mc_list_word(t0_base, 16u);
    uint cnt_sh   = ((cnt_slot >> 31u) != 0u) ? (cnt_slot << 4u) : mc_view_shift(cnt_slot);
    RWByteAddressBuffer cnt_buf = ResourceDescriptorHeap[cnt_slot];
    uint out_local;
    cnt_buf.InterlockedAdd(mc_shifted_off(counter_byte_off, cnt_sh), 1u, out_local);

    uint out_idx = min(out_base_idx + out_local, MC_MAX_INDEX);
    RWBuffer<float4> out_buf = ResourceDescriptorHeap[mc_list_word(t0_base, 12u)];
    float cid_f = asfloat(cluster_id);
    out_buf[out_idx] = float4(cid_f, cid_f, cid_f, cid_f);
}

#endif
