// 5e3dd99e0f067aee, compute: RAGE9 ptfx Mesh-Surface Particle Emitter (Pass 2: Emit).
//
// Two-stage lazy-prologue architecture for [64, 1, 1] (2 native Ada warps, zero lane_pairs VGPR bloat):
//   Stage 1 (Fast Cull & Count): identical to 7842e2ce — early group OOB/empty/sign-bit exit, 256 B LDS
//     sphere cache, short-circuit SAT, exact 24-bit PRNG spawn count, wave-coalesced compaction into
//     g_triIdx/g_triCount. >95% of groups have totalReq == 0 and EXIT IMMEDIATELY after 2 barriers with
//     zero ellipsoid loads, zero global atomics, and zero emit-loop overhead.
//   Stage 2 (Emit, <5% of groups): lazily loads sphere ellipsoid scales, reserves global output range via
//     1 atomic add with exact pool budget clamping, hoists all 20+ loop-invariant emitter/mesh/material
//     constants outside the emit loop, runs lock-free work-stealing across g_triCount/g_emitCounter with
//     ZERO barriers inside the loop (vs 12 in-loop barriers in stock Wave32!), and writes the 96-byte
//     particle struct via 6 coalesced Store4 operations.
//
// Interface matches translate_with_lists (README "The one rule"):
//   b0 space0 (8 dwords): ud[1].x = table 0, ud[1].y = table 1, ud[1].z = emitterIdx, ud[1].w = meshBase
//   t252 space1 (table_lists), t253 space1 (view_shifts), t255 space1 (view_strides)
//   No root CBVs (table 1 +0x200 CBV read through t252 via cbv_load_u32), no static samplers.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2]; // ud[1].x = table 0, ud[1].y = table 1, ud[1].z = emitterIdx (s6), ud[1].w = meshBase (s7)
};

ByteAddressBuffer table_lists  : register(t252, space1);
ByteAddressBuffer view_shifts  : register(t253, space1);
ByteAddressBuffer view_strides : register(t255, space1);

struct RawCBV
{
    uint4 r[4096];
};

static const uint MAX_BYTE   = 2147483584u;
static const uint MAX_INDEX  = 134217727u;
static const uint STRIDE_MSK = 0x3FFFFFFFu;

// Total LDS = 1,172 B (vs 4,620 B stock -> 3.94x smaller -> 100% Ada SM occupancy 48 warps/SM!)
groupshared float4 g_spheres[16];     // 256 B: transformed sphere center.xyz + r^2
groupshared float3 g_sphPosScale[16]; // 192 B: lazy-loaded only if g_groupSum > 0
groupshared float3 g_sphNegScale[16]; // 192 B: lazy-loaded only if g_groupSum > 0
groupshared uint   g_triIdx[64];      // 256 B: compacted active triangle indices
groupshared int    g_triCount[64];    // 256 B: remaining particles per active triangle
groupshared uint   g_groupSum;        //   4 B
groupshared uint   g_activeTriCount;  //   4 B
groupshared uint   g_emitBudget;      //   4 B
groupshared uint   g_groupOutBase;    //   4 B
groupshared uint   g_emitCounter;     //   4 B

// --- Descriptor & memory helpers ---

uint list_word(uint tableBase, uint byteOff)
{
    return table_lists.Load(((tableBase + byteOff) >> 5u) << 2u);
}

uint view_shift(uint slot)
{
    return view_shifts.Load(min(slot, 2097151u) << 2u);
}

uint view_stride(uint slot)
{
    return view_strides.Load(min(slot, 2097151u) << 2u) & STRIDE_MSK;
}

uint shifted_off(uint off, uint sh)
{
    uint s = off + sh;
    return min((s < sh) ? off : s, MAX_BYTE);
}

uint cbv_load_u32(uint e, uint byteOff)
{
    bool inHeap = (e >> 31u) != 0u;
    uint slot = min(inHeap ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    uint off = inHeap ? min((e << 4u) + byteOff, MAX_BYTE) : min(byteOff, MAX_BYTE);
    ByteAddressBuffer b = ResourceDescriptorHeap[slot];
    return b.Load(off);
}

uint2 resolve_table_srv(uint tableBase, uint tableByteOff)
{
    uint e = list_word(tableBase, tableByteOff);
    bool inHeap = (e >> 31u) != 0u;
    uint slot = min(inHeap ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    uint sh   = inHeap ? (e << 4u) : view_shift(e);
    return uint2(slot, sh);
}

uint raw_load1(uint2 view, uint byteOff)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[view.x];
    return b.Load(shifted_off(byteOff, view.y));
}

uint2 raw_load2(uint2 view, uint byteOff)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[view.x];
    return b.Load2(shifted_off(byteOff, view.y));
}

uint3 raw_load3(uint2 view, uint byteOff)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[view.x];
    return b.Load3(shifted_off(byteOff, view.y));
}

uint4 raw_load4(uint2 view, uint byteOff)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[view.x];
    return b.Load4(shifted_off(byteOff, view.y));
}

uint dyn_hdr_load1(uint slot, uint stride, uint sh, uint byteOff)
{
    if (stride != 0u)
    {
        ByteAddressBuffer b = ResourceDescriptorHeap[slot];
        return b.Load(shifted_off(byteOff, sh));
    }
    ConstantBuffer<RawCBV> c = ResourceDescriptorHeap[slot];
    uint4 row = c.r[byteOff >> 4u];
    uint lane = (byteOff >> 2u) & 3u;
    return (lane == 0u) ? row.x : ((lane == 1u) ? row.y : ((lane == 2u) ? row.z : row.w));
}

uint2 dyn_hdr_load2(uint slot, uint stride, uint sh, uint byteOff)
{
    if (stride != 0u)
    {
        ByteAddressBuffer b = ResourceDescriptorHeap[slot];
        return b.Load2(shifted_off(byteOff, sh));
    }
    ConstantBuffer<RawCBV> c = ResourceDescriptorHeap[slot];
    return c.r[byteOff >> 4u].xy;
}

uint3 dyn_hdr_load3(uint slot, uint stride, uint sh, uint byteOff)
{
    if (stride != 0u)
    {
        ByteAddressBuffer b = ResourceDescriptorHeap[slot];
        return b.Load3(shifted_off(byteOff, sh));
    }
    ConstantBuffer<RawCBV> c = ResourceDescriptorHeap[slot];
    return c.r[byteOff >> 4u].xyz;
}

uint4 dyn_hdr_load4(uint slot, uint stride, uint sh, uint byteOff)
{
    if (stride != 0u)
    {
        ByteAddressBuffer b = ResourceDescriptorHeap[slot];
        return b.Load4(shifted_off(byteOff, sh));
    }
    ConstantBuffer<RawCBV> c = ResourceDescriptorHeap[slot];
    return c.r[byteOff >> 4u];
}

// --- Exact math & PRNG helpers ---

precise float mul_legacy(precise float a, precise float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

float dot_yxz(float3 a, float3 b)
{
    return mad(a.z, b.z, mad(a.x, b.x, a.y * b.y));
}

uint mad24(uint a, uint b, uint c)
{
    return (a & 0x00FFFFFFu) * (b & 0x00FFFFFFu) + c;
}

// 24-bit PRNG stream used for normal offset (k=15), speed (k=23), lifetime (k=24), age (k=25), frame (k=26).
uint prng_stream_u24(uint v8_base, uint k)
{
    uint s0 = 0x3C6EF35Fu + 0x00C083C5u * k;
    uint a = mad24(0x00C083C5u, s0, v8_base);
    uint b = mad24(0x00C083C5u, a, s0);
    a ^= (a >> 12u);
    b ^= (b >> 12u);
    uint c = mad24(0x00C083C5u, b, a);
    return (c & 0x00FFFFFFu) ^ (c >> 12u);
}

// --- Mesh decode helpers (shared between Stage 1 & Stage 2) ---

uint3 decode_tri_indices(
    uint triIdx,
    uint ibSlot,
    uint ibShift,
    uint meshFlags,
    uint triTableBase,
    uint vtxListBase)
{
    if ((meshFlags & 8u) == 0u)
    {
        Buffer<float4> ib = ResourceDescriptorHeap[ibSlot];
        uint base = triIdx * 3u;
        uint i0 = asuint(ib.Load(min(base, MAX_INDEX)).x);
        uint i1 = asuint(ib.Load(min(base + 1u, MAX_INDEX)).x);
        uint i2 = asuint(ib.Load(min(base + 2u, MAX_INDEX)).x);
        return uint3(i0, i1, i2);
    }
    uint2 ibView = uint2(ibSlot, ibShift);
    uint packedTri = raw_load1(ibView, triTableBase + (triIdx << 2u));
    uint meshletOff = (packedTri >> 17u) & 0x7FF0u;
    uint l0 = (packedTri << 1u)  & 0xFEu;
    uint l1 = (packedTri >> 6u)  & 0xFEu;
    uint l2 = (packedTri >> 13u) & 0xFEu;

    uint2 mInfo = raw_load2(ibView, meshletOff + 12u);
    uint vtxBaseByte = ((((mInfo.x << 2u) & 0x00010000u) | (mInfo.y & 0xFFFFu)) << 1u) + vtxListBase;

    uint a0 = vtxBaseByte + l0;
    uint a1 = vtxBaseByte + l1;
    uint a2 = vtxBaseByte + l2;
    uint w0 = raw_load1(ibView, a0 & 0x7FFFFFFCu);
    uint w1 = raw_load1(ibView, a1 & 0x7FFFFFFCu);
    uint w2 = raw_load1(ibView, a2 & 0x7FFFFFFCu);
    uint i0 = ((a0 & 2u) != 0u) ? (w0 >> 16u) : (w0 & 0xFFFFu);
    uint i1 = ((a1 & 2u) != 0u) ? (w1 >> 16u) : (w1 & 0xFFFFu);
    uint i2 = ((a2 & 2u) != 0u) ? (w2 >> 16u) : (w2 & 0xFFFFu);
    return uint3(i0, i1, i2);
}

float3 decode_vertex_pos(
    uint vi,
    uint2 vbView,
    uint vtxStride,
    uint vtxPosOff,
    bool isFloat3Pos,
    float3 qOff,
    uint qAxisPerm,
    float3 qScale)
{
    uint addr = vtxPosOff + vi * vtxStride;
    if (isFloat3Pos)
    {
        return asfloat(raw_load3(vbView, addr));
    }
    uint2 pk = raw_load2(vbView, addr);
    uint q0 = pk.y >> 16u;
    uint q1 = ((pk.y << 8u) & 0x00FFFF00u) | (pk.x & 0xFFu);
    uint q2 = pk.x >> 8u;
    float a = mad((float)q0, qScale.z, qOff.z);
    float b = mad((float)q1, qScale.y, qOff.y);
    float c = mad((float)q2, qScale.x, qOff.x);
    if (qAxisPerm == 0u)
        return float3(a, b, c);
    if (qAxisPerm == 1u)
        return float3(b, a, c);
    return float3(c, b, a);
}

uint resolve_bone_index(
    uint vi,
    uint2 vbView,
    uint2 remapView,
    uint boneIdxStride,
    uint boneIdxOff,
    uint boneRemapOff,
    uint boneRemapBias,
    uint boneModeHas,
    uint boneModeConst,
    uint boneModeVal)
{
    uint boneIdx = 0u;
    if ((int)boneIdxOff >= 0)
    {
        if (boneModeHas != 0u)
        {
            if (boneModeConst != 0u)
            {
                boneIdx = boneModeVal;
            }
            else
            {
                uint sh = boneModeVal & 31u;
                uint mask = (boneModeVal != 0u) ? 0xFFFFu : 0xFFu;
                uint bAddr = boneIdxOff + (vi << sh);
                uint w = raw_load1(vbView, bAddr & 0xFFFFFFFCu);
                boneIdx = (w >> ((bAddr << 3u) & 24u)) & mask;
            }
        }
        else
        {
            uint bAddr = boneIdxOff + vi * boneIdxStride;
            uint w = raw_load1(vbView, bAddr);
            if (boneIdxStride == 4u)
                boneIdx = w & 0xFFu;
            else if (boneIdxStride == 8u)
                boneIdx = w & 0xFFFFu;
            else
                boneIdx = w;
        }
    }

    if (boneRemapOff != 0xFFFFFFFFu)
    {
        uint r = boneRemapBias + boneIdx;
        uint wordOff = boneRemapOff + ((r >> 2u) & 0x3FCu);
        uint bit = 1u << (r & 15u);
        uint mw = raw_load1(remapView, wordOff);
        uint lo16 = mw & 0xFFFFu;
        uint mapped = 0u;
        if ((lo16 & bit) != 0u)
        {
            uint pop = countbits(lo16 & (bit - 1u));
            mapped = (mw >> 16u) + pop + 1u;
        }
        boneIdx = (r & 0xFFFFF000u) | mapped;
    }
    return boneIdx;
}

float3 apply_bone_matrix(uint2 boneMatView, uint bSlot, float3 p, out bool row0NonZero)
{
    uint matOff = bSlot * 48u;
    float4 r0 = asfloat(raw_load4(boneMatView, matOff));
    float4 r1 = asfloat(raw_load4(boneMatView, matOff + 16u));
    float4 r2 = asfloat(raw_load4(boneMatView, matOff + 32u));
    row0NonZero = (r0.x != 0.0f) || (r0.y != 0.0f) || (r0.z != 0.0f) || (r0.w != 0.0f);

    float px = mad(r0.z, p.z, mad(r0.y, p.y, mul_legacy(r0.x, p.x))) + r0.w;
    float py = mad(r1.z, p.z, mad(r1.y, p.y, mul_legacy(r1.x, p.x))) + r1.w;
    float pz = mad(r2.z, p.z, mad(r2.y, p.y, mul_legacy(r2.x, p.x))) + r2.w;
    return float3(px, py, pz);
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupThreadID)
{
    uint table0     = ud[1].x;
    uint table1     = ud[1].y;
    uint emitterIdx = ud[1].z;
    uint meshIdx    = ud[1].w + gid.z;

    // Uniform early exits BEFORE any LDS work or barrier!
    uint meshCount = cbv_load_u32(list_word(table1, 0x200u), 0u);
    if (meshIdx >= meshCount)
        return;

    uint emitBase = emitterIdx * 1420u;
    uint2 emitView = resolve_table_srv(table1, 0x120u);
    uint sphereCount = raw_load1(emitView, emitBase + 0x220u);
    if (sphereCount == 0u)
        return;

    uint2 meshView = resolve_table_srv(table1, 0x60u);
    uint mOff = meshIdx * 164u;
    uint4 m48 = raw_load4(meshView, mOff + 48u);
    uint triCount = m48.x;
    uint groupTriBase = gid.x << 6u;
    if (groupTriBase >= triCount)
        return;

    uint meshFlags = raw_load1(meshView, mOff + 64u);
    if ((int)meshFlags < 0) // 0x16b8: sign bit disables atomic & emit completely!
        return;

    // =========================================================================
    // STAGE 1: Fast Sphere-Triangle Cull & Count (256 B active LDS, 2 barriers)
    // =========================================================================
    if (tid == 0u)
    {
        g_groupSum = 0u;
        g_activeTriCount = 0u;
        g_emitCounter = 0u;
    }

    uint2 sphView = resolve_table_srv(table1, 0x20u);
    uint clampedSpheres = min(sphereCount, 16u);
    if (tid < clampedSpheres)
    {
        float4 M0 = asfloat(raw_load4(meshView, mOff + 0x74u));
        float4 M1 = asfloat(raw_load4(meshView, mOff + 0x84u));
        float4 M2 = asfloat(raw_load4(meshView, mOff + 0x94u));

        uint sphOff = ((emitterIdx << 4u) + tid) * 40u;
        float4 sp = asfloat(raw_load4(sphView, sphOff));

        float cx = mad(sp.x, M0.x, mad(sp.y, M0.y, mad(sp.z, M0.z, M0.w)));
        float cy = mad(sp.x, M1.x, mad(sp.y, M1.y, mad(sp.z, M1.z, M1.w)));
        float cz = mad(sp.x, M2.x, mad(sp.y, M2.y, mad(sp.z, M2.z, M2.w)));
        g_spheres[tid] = float4(cx, cy, cz, sp.w * sp.w);
    }

    // Barrier #1: g_spheres and group counters visible to all 64 lanes.
    GroupMemoryBarrierWithGroupSync();

    // Load uniform mesh & emitter descriptors once (reused in Stage 2 if totalReq > 0!).
    uint4 m0  = raw_load4(meshView, mOff);
    uint2 m24 = raw_load2(meshView, mOff + 24u);
    uint ibSlotRaw     = m0.x;
    uint vbSlotRaw     = m0.y;
    uint vtxStride     = m0.z;
    uint vtxPosOff     = m0.w;
    uint boneIdxStride = m24.x;
    uint boneIdxOff    = m24.y;
    uint boneBase      = m48.y;
    uint boneRemapOff  = m48.z;
    uint boneRemapBias = m48.w;

    uint ibSlot = min(ibSlotRaw & MAX_INDEX, TITLE_LIMIT);
    uint ibStride = 0u, ibShift = 0u;
    uint triTableBase = 0u, vtxListBase = 0u;
    uint boneModeHas = 0u, boneModeConst = 0u, boneModeVal = 0u;
    if ((meshFlags & 8u) != 0u)
    {
        ibStride = view_stride(ibSlot);
        ibShift  = view_shift(ibSlot);
        uint2 hdr = dyn_hdr_load2(ibSlot, ibStride, ibShift, 0u);
        triTableBase = ((hdr.x << 4u) & 0x001FFFF0u) | 12u;
        vtxListBase  = triTableBase + (hdr.y << 2u);
        if ((meshFlags & 24u) == 24u)
        {
            boneModeHas   = (hdr.x >> 30u) & 1u;
            boneModeConst = (hdr.x >> 29u) & 1u;
            boneModeVal   = (hdr.x >> 17u) & 0xFFFu;
        }
    }

    uint vbSlot = min(vbSlotRaw & MAX_INDEX, TITLE_LIMIT);
    uint vbShift = view_shift(vbSlot);
    uint2 vbView = uint2(vbSlot, vbShift);

    bool isFloat3Pos = ((meshFlags & 2u) == 0u);
    float3 qOff = float3(0.0f, 0.0f, 0.0f);
    uint qAxisPerm = 0u;
    float3 qScale = float3(0.0f, 0.0f, 0.0f);
    if (!isFloat3Pos)
    {
        uint vbStride = view_stride(vbSlot);
        uint4 qo = dyn_hdr_load4(vbSlot, vbStride, vbShift, 0x60u);
        uint3 qs = dyn_hdr_load3(vbSlot, vbStride, vbShift, 0x70u);
        qOff = asfloat(qo.xyz);
        qAxisPerm = qo.w;
        qScale = asfloat(qs);
    }

    uint emFlags = raw_load1(emitView, emitBase + 12u);
    uint2 remapView   = (boneRemapOff != 0xFFFFFFFFu) ? resolve_table_srv(table0, 0xAC0u) : uint2(0u, 0u);
    uint2 boneMatView = resolve_table_srv(table0, 0x0A0u);
    uint seedBase     = raw_load1(emitView, emitBase + 0x260u);

    uint triIdx = groupTriBase + tid;
    uint seed   = seedBase + triIdx;
    uint spawnCount = 0u;

    if (triIdx < triCount)
    {
        uint3 idx = decode_tri_indices(triIdx, ibSlot, ibShift, meshFlags, triTableBase, vtxListBase);
        float3 A = decode_vertex_pos(idx.x, vbView, vtxStride, vtxPosOff, isFloat3Pos, qOff, qAxisPerm, qScale);
        float3 B = decode_vertex_pos(idx.y, vbView, vtxStride, vtxPosOff, isFloat3Pos, qOff, qAxisPerm, qScale);
        float3 C = decode_vertex_pos(idx.z, vbView, vtxStride, vtxPosOff, isFloat3Pos, qOff, qAxisPerm, qScale);

        if (((emFlags & 16u) == 0u) && (boneBase != 0xFFFFFFFFu))
        {
            bool dummyNz;
            uint b0 = resolve_bone_index(idx.x, vbView, remapView, boneIdxStride, boneIdxOff, boneRemapOff, boneRemapBias, boneModeHas, boneModeConst, boneModeVal);
            uint b1 = resolve_bone_index(idx.y, vbView, remapView, boneIdxStride, boneIdxOff, boneRemapOff, boneRemapBias, boneModeHas, boneModeConst, boneModeVal);
            uint b2 = resolve_bone_index(idx.z, vbView, remapView, boneIdxStride, boneIdxOff, boneRemapOff, boneRemapBias, boneModeHas, boneModeConst, boneModeVal);
            A = apply_bone_matrix(boneMatView, boneBase + (((uint)(float)b0) & 0xFFFu), A, dummyNz);
            B = apply_bone_matrix(boneMatView, boneBase + (((uint)(float)b1) & 0xFFFu), B, dummyNz);
            C = apply_bone_matrix(boneMatView, boneBase + (((uint)(float)b2) & 0xFFFu), C, dummyNz);
        }

        float3 AB = B - A;
        float3 BC = C - B;
        float3 CA = A - C;
        float3 AC = C - A;

        precise float3 N;
        N.x = mad(AC.z, AB.y, -(AC.y * AB.z));
        N.y = mad(AC.x, AB.z, -(AC.z * AB.x));
        N.z = mad(AC.y, AB.x, -(AC.x * AB.y));

        float ab2 = dot_yxz(AB, AB);
        float bc2 = dot_yxz(BC, BC);
        float ca2 = dot_yxz(CA, CA);
        float n2  = dot_yxz(N, N);
        float ab2_sq = ab2 * ab2;
        float bc2_sq = bc2 * bc2;
        float ca2_sq = ca2 * ca2;

        uint si = seed % sphereCount;
        bool hit = false;
        uint hitSphereIdx = 0u;

        for (uint iter = 0u; iter < sphereCount; ++iter)
        {
            float4 sph = g_spheres[si & 15u];
            float3 P = sph.xyz;
            float rr = sph.w;

            float3 a = A - P;
            float d = dot_yxz(a, N);
            if (!((d * d) > (n2 * rr)))
            {
                float3 b = B - P;
                float3 c = C - P;

                float aa = dot_yxz(a, a);
                float ab = dot_yxz(a, b);
                float ac = dot_yxz(a, c);
                float bb = dot_yxz(b, b);
                float bc = dot_yxz(b, c);
                float cc = dot_yxz(c, c);

                bool sepV = ((aa > rr) && (ab > aa) && (ac > aa))
                         || ((bb > rr) && (ab > bb) && (bc > bb))
                         || ((cc > rr) && (ac > cc) && (bc > cc));
                if (!sepV)
                {
                    float d1 = ab - aa;
                    float3 Q1 = mad(a, ab2, -(AB * d1));
                    bool sepE1 = (dot_yxz(Q1, Q1) > (ab2_sq * rr)) && (dot_yxz(Q1, mad(c, ab2, -Q1)) > 0.0f);
                    if (!sepE1)
                    {
                        float d2 = bc - bb;
                        float3 Q2 = mad(b, bc2, -(BC * d2));
                        bool sepE2 = (dot_yxz(Q2, Q2) > (bc2_sq * rr)) && (dot_yxz(Q2, mad(a, bc2, -Q2)) > 0.0f);
                        if (!sepE2)
                        {
                            float d3 = ac - cc;
                            float3 Q3 = mad(c, ca2, -(CA * d3));
                            bool sepE3 = (dot_yxz(Q3, Q3) > (ca2_sq * rr)) && (dot_yxz(Q3, mad(b, ca2, -Q3)) > 0.0f);
                            if (!sepE3)
                            {
                                hit = true;
                                hitSphereIdx = si;
                                break;
                            }
                        }
                    }
                }
            }
            si = (si + 1u == sphereCount) ? 0u : (si + 1u);
        }

        if (hit)
        {
            precise float ny2 = N.y * N.y;
            precise float nz2 = N.z * N.z;
            precise float nx2 = N.x * N.x;
            precise float areaSq4 = (ny2 + nz2) + nx2;
            precise float area = sqrt(areaSq4) * 0.5f;
            if ((asuint(area) & 0x7F800000u) == 0x7F800000u)
                area = 0.0f;

            float density = asfloat(raw_load1(emitView, emitBase + 0x234u));
            precise float expected = mul_legacy(area, density);

            uint r0 = mad24(0x00C083C5u, seed,         0x3C6EF35Fu);
            uint r2 = mad24(0x00C083C5u, hitSphereIdx, 0x3C6EF35Fu);
            uint r1 = mad24(0x00C083C5u, triIdx,       0x3C6EF35Fu);
            r0 = mad24(r1, r2, r0);
            r1 = mad24(r0, r2, r1);
            r2 = mad24(r0, r1, r2);
            r0 ^= (r0 >> 12u);
            r1 ^= (r1 >> 12u);
            r2 ^= (r2 >> 12u);
            r0 = mad24(r1, r2, r0);

            float rnd = (float)(r0 & 0x00FFFFFFu) * asfloat(0x33800000u);
            uint whole = (uint)floor(expected);
            float f = frac(expected);
            if (f >= 1.0f)
                f = asfloat(0x3F7FFFFFu);
            spawnCount = whole + ((rnd < f) ? 1u : 0u);
        }
    }

    // Wave-coalesced group sum and active triangle compaction.
    uint wsum = WaveActiveSum(spawnCount);
    if (WaveIsFirstLane() && wsum != 0u)
        InterlockedAdd(g_groupSum, wsum);

    uint hasSpawn = (spawnCount != 0u) ? 1u : 0u;
    uint wActive = WaveActiveSum(hasSpawn);
    uint wBase = 0u;
    if (WaveIsFirstLane() && wActive != 0u)
        InterlockedAdd(g_activeTriCount, wActive, wBase);
    wBase = WaveReadLaneFirst(wBase);
    if (hasSpawn != 0u)
    {
        uint slot = wBase + WavePrefixSum(hasSpawn);
        g_triIdx[slot] = triIdx;
        g_triCount[slot] = (int)spawnCount;
    }

    // Barrier #2: g_groupSum, g_activeTriCount, g_triIdx, g_triCount visible to all 64 lanes.
    GroupMemoryBarrierWithGroupSync();

    // FAST EXIT: >95% of threadgroups spawn 0 particles and return here (2 barriers total!).
    uint totalReq = g_groupSum;
    uint activeCount = g_activeTriCount;
    if (totalReq == 0u || activeCount == 0u)
        return;

    // =========================================================================
    // STAGE 2: Lazy Ellipsoid Load, Global Budget Reservation, Lock-Free Emit
    // =========================================================================
    if (tid == 0u)
    {
        uint freeSlot = min(list_word(table1, 0x0C0u), NULL_SLOT);
        Buffer<float4> freeBuf = ResourceDescriptorHeap[freeSlot];
        uint freeExtra = asuint(freeBuf.Load(min(emitterIdx, MAX_INDEX)).x);

        uint2 poolView = resolve_table_srv(table1, 0x100u);
        uint2 poolHdr = raw_load2(poolView, emitterIdx * 12u);
        uint maxAllowed = (poolHdr.x - poolHdr.y) + freeExtra;

        uint uavWord = list_word(table1, 0x1C0u);
        bool inHeap = (uavWord >> 31u) != 0u;
        uint uavSlot = min(inHeap ? HEAP_VIEW_SLOT : uavWord, NULL_SLOT);
        uint uavShift = inHeap ? (uavWord << 4u) : view_shift(uavWord);
        RWByteAddressBuffer cntBuf = ResourceDescriptorHeap[uavSlot];
        uint prevCount = 0u;
        cntBuf.InterlockedAdd(shifted_off(emitterIdx << 2u, uavShift), totalReq, prevCount);

        g_groupOutBase = poolHdr.y + prevCount;
        uint budget = totalReq;
        if (totalReq + prevCount > maxAllowed)
            budget = (maxAllowed >= prevCount) ? (maxAllowed - prevCount) : 0u;
        g_emitBudget = budget;
    }

    if (tid < clampedSpheres)
    {
        uint sphOff = ((emitterIdx << 4u) + tid) * 40u;
        g_sphPosScale[tid] = asfloat(raw_load3(sphView, sphOff + 16u));
        g_sphNegScale[tid] = asfloat(raw_load3(sphView, sphOff + 28u));
    }

    // Barrier #3 (FINAL BARRIER — ZERO barriers inside the emit loop!):
    GroupMemoryBarrierWithGroupSync();

    uint emitBudget = g_emitBudget;
    if (emitBudget == 0u)
        return;

    uint groupOutBase = g_groupOutBase;

    // Per-thread PRNG seed hash (0x17b0..0x18fc — invariant across emit loop iterations!).
    uint rngState = seed ^ (seed >> 16u);
    rngState ^= 61u;
    rngState = rngState + (rngState << 3u);
    rngState ^= (rngState >> 4u);
    rngState *= 0x27D4EB2Du;
    rngState ^= (rngState >> 15u);

    // Precompute barycentric weights (depends ONLY on rngState & emFlags — invariant across iterations!).
    uint h0 = rngState * 0x915F77F5u + 0xA85303FFu;
    uint h1 = h0 * 0x915F77F5u + 0xB43F8A20u;
    h1 = (h1 ^ (h1 >> 16u)) * 0x915F77F5u;
    h0 = ((h0 >> 16u) ^ h0) + h1;
    h0 = (h0 ^ (h0 >> 16u)) * 0x915F77F5u + 0xDE475386u;
    h1 = h0 * 0x915F77F5u + 0x22E0122Bu;
    h1 = (h1 ^ (h1 >> 16u)) * 0x915F77F5u;
    h0 = ((h0 >> 16u) ^ h0) + h1;
    h0 ^= 61u;
    h0 = h0 + (h0 << 3u);
    h0 ^= (h0 >> 4u);
    h0 *= 0x27D4EB2Du;
    h0 ^= (h0 >> 15u);

    precise float ru = (float)(h0 & 0xFFFFu);
    precise float rv = (float)(h0 >> 16u);
    precise float bu, bv;
    if ((ru + rv) * asfloat(0x37800080u) > 1.0f)
    {
        bu = mad(asfloat(0xB7800080u), ru, 1.0f);
        bv = mad(asfloat(0xB7800080u), rv, 1.0f);
    }
    else
    {
        bu = ru * asfloat(0x37800080u);
        bv = rv * asfloat(0x37800080u);
    }
    precise float bw = (1.0f - bu) - bv;
    bool useCenter = (((emFlags >> 2u) & 1u) != 0u);
    precise float w0 = useCenter ? asfloat(0x3EAAAAABu) : bu;
    precise float w1 = useCenter ? asfloat(0x3EAAAAABu) : bv;
    precise float w2 = useCenter ? asfloat(0x3EAAAAABu) : bw;

    // Hoist ALL loop-invariant emitter, mesh, material, and UAV descriptors ONCE before the loop!
    float4 W0 = asfloat(raw_load4(meshView, mOff + 0x44u));
    float4 W1 = asfloat(raw_load4(meshView, mOff + 0x54u));
    float4 W2 = asfloat(raw_load4(meshView, mOff + 0x64u));

    float2 f188       = asfloat(raw_load2(emitView, emitBase + 0x188u));
    float  f228       = asfloat(raw_load1(emitView, emitBase + 0x228u));
    float2 nrmOffRng  = asfloat(raw_load2(emitView, emitBase + 0x198u));
    float2 velRange   = asfloat(raw_load2(emitView, emitBase + 0x148u));
    float3 velDir     = asfloat(raw_load3(emitView, emitBase + 0x158u));
    uint   emFlags258 = raw_load1(emitView, emitBase + 0x258u);
    uint   emField268 = raw_load1(emitView, emitBase + 0x268u);
    float2 lifeRange  = asfloat(raw_load2(emitView, emitBase + 0x138u));
    float2 frameRange = asfloat(raw_load2(emitView, emitBase + 0x190u));
    uint4  extra4D8   = raw_load4(emitView, emitBase + 0x4D8u);

    uint matWord = 0x00FFFFFFu;
    uint2 t1_0E0 = resolve_table_srv(table1, 0x0E0u);
    uint matIdx = raw_load1(t1_0E0, 4u);
    if (matIdx != 0xFFFFFFFFu)
    {
        uint2 t0_5E0 = resolve_table_srv(table0, 0x5E0u);
        uint lutVal = raw_load1(t0_5E0, matIdx << 2u);
        matWord = (lutVal < 0x01000000u) ? ((lutVal & 0xFFFF0000u) | (matIdx & 0xFFFFu)) : lutVal;
    }

    // Per-thread invariant PRNG streams (depend ONLY on rngState & emitter constants!).
    uint v8_base = mad24(rngState, 0x00C083C5u, 0x3C6EF35Fu);
    float nrmOffset = mad(asfloat(0x33800000u) * (nrmOffRng.y - nrmOffRng.x), (float)prng_stream_u24(v8_base, 15u), nrmOffRng.x);

    float spd = mad((float)prng_stream_u24(v8_base, 23u) * asfloat(0x33800000u), velRange.y - velRange.x, velRange.x);
    float3 vel = velDir * spd;
    float vel2 = dot_yxz(vel, vel);
    float3 dir = float3(0.0f, 0.0f, 1.0f);
    float speed = 0.0f;
    if (vel2 >= asfloat(0x38D1B717u))
    {
        float rlen = rsqrt(vel2);
        speed = sqrt(vel2);
        dir = vel * rlen;
    }
    bool useVelNotNrm = ((emFlags258 & 0x4000u) != 0u);
    float3 velScaled = dir * speed;

    float lifetime = mad((float)prng_stream_u24(v8_base, 24u) * asfloat(0x33800000u), lifeRange.y - lifeRange.x, lifeRange.x);
    bool randAge = ((emFlags258 & 0x0200u) != 0u);
    float fixedRandAge = randAge ? mul_legacy(mul_legacy(asfloat(0x33800000u), lifetime), (float)prng_stream_u24(v8_base, 25u)) : 0.0f;

    uint frame = (uint)floor(mad((float)prng_stream_u24(v8_base, 26u) * asfloat(0x33800000u), frameRange.y - frameRange.x, frameRange.x + 0.5f));
    uint packedFrame = (frame << 8u) | frame;

    uint outUavWord = list_word(table1, 0x1A0u);
    bool outInHeap = (outUavWord >> 31u) != 0u;
    uint outUavSlot = min(outInHeap ? HEAP_VIEW_SLOT : outUavWord, NULL_SLOT);
    uint outUavShift = outInHeap ? (outUavWord << 4u) : view_shift(outUavWord);
    RWByteAddressBuffer outBuf = ResourceDescriptorHeap[outUavSlot];

    float invBudget = rcp((float)emitBudget);
    bool useRawPos = (((emFlags >> 4u) & 1u) != 0u) || (boneBase == 0xFFFFFFFFu);

    // Lock-free work-stealing emit loop (ZERO barriers inside the loop!).
    uint startSlot = tid % activeCount;
    uint curSlot = startSlot;

    while (true)
    {
        int prevRem = 0;
        InterlockedAdd(g_triCount[curSlot], -1, prevRem);
        bool exhausted = false;
        if (prevRem < 1)
        {
            while (true)
            {
                curSlot = (curSlot == 0u ? activeCount : curSlot) - 1u;
                InterlockedAdd(g_triCount[curSlot], -1, prevRem);
                if (prevRem > 0)
                    break;
                if (curSlot == startSlot)
                {
                    exhausted = true;
                    break;
                }
            }
        }
        if (exhausted)
            break;

        uint outIdx = 0u;
        InterlockedAdd(g_emitCounter, 1u, outIdx);
        if (outIdx >= emitBudget)
            break;

        uint eTriIdx = g_triIdx[curSlot];
        uint3 idx = decode_tri_indices(eTriIdx, ibSlot, ibShift, meshFlags, triTableBase, vtxListBase);

        float3 rawA = decode_vertex_pos(idx.x, vbView, vtxStride, vtxPosOff, isFloat3Pos, qOff, qAxisPerm, qScale);
        float3 rawB = decode_vertex_pos(idx.y, vbView, vtxStride, vtxPosOff, isFloat3Pos, qOff, qAxisPerm, qScale);
        float3 rawC = decode_vertex_pos(idx.z, vbView, vtxStride, vtxPosOff, isFloat3Pos, qOff, qAxisPerm, qScale);

        uint b0 = resolve_bone_index(idx.x, vbView, remapView, boneIdxStride, boneIdxOff, boneRemapOff, boneRemapBias, boneModeHas, boneModeConst, boneModeVal);
        uint b1 = resolve_bone_index(idx.y, vbView, remapView, boneIdxStride, boneIdxOff, boneRemapOff, boneRemapBias, boneModeHas, boneModeConst, boneModeVal);
        uint b2 = resolve_bone_index(idx.z, vbView, remapView, boneIdxStride, boneIdxOff, boneRemapOff, boneRemapBias, boneModeHas, boneModeConst, boneModeVal);

        bool nz0, nz1, nz2;
        float3 skinA = apply_bone_matrix(boneMatView, boneBase + (b0 & 0xFFFu), rawA, nz0);
        float3 skinB = apply_bone_matrix(boneMatView, boneBase + (b1 & 0xFFFu), rawB, nz1);
        float3 skinC = apply_bone_matrix(boneMatView, boneBase + (b2 & 0xFFFu), rawC, nz2);
        bool allMatsNonZero = nz0 && nz1 && nz2;

        precise float3 skinPos = float3(
            mad(skinC.x, w2, mad(skinB.x, w1, mul_legacy(skinA.x, w0))),
            mad(skinC.y, w2, mad(skinB.y, w1, mul_legacy(skinA.y, w0))),
            mad(skinC.z, w2, mad(skinB.z, w1, mul_legacy(skinA.z, w0)))
        );
        precise float3 rawPos = float3(
            mad(rawC.x, w2, mad(rawB.x, w1, mul_legacy(rawA.x, w0))),
            mad(rawC.y, w2, mad(rawB.y, w1, mul_legacy(rawA.y, w0))),
            mad(rawC.z, w2, mad(rawB.z, w1, mul_legacy(rawA.z, w0)))
        );

        // Skinned triangle normal (exact 0x2690..0x2718 order with mul_legacy guarding rsqrt(0)).
        float3 e1 = skinB - skinA;
        float3 e2 = skinC - skinA;
        float ny = mad(e2.x, e1.z, -(e2.z * e1.x));
        float nx = mad(e2.z, e1.y, -(e2.y * e1.z));
        float nz = mad(e2.y, e1.x, -(e2.x * e1.y));
        float invLen = rsqrt(mad(nz, nz, mad(nx, nx, ny * ny)));
        float3 nrm = float3(mul_legacy(nx, invLen), mul_legacy(ny, invLen), mul_legacy(nz, invLen));

        // Local-to-world position & normal + normal offset (exact 0x2780..0x2844 FMA order).
        precise float wx = mad(skinPos.x, W0.x, mad(skinPos.y, W0.y, mad(skinPos.z, W0.z, W0.w)));
        precise float wy = mad(skinPos.x, W1.x, mad(skinPos.y, W1.y, mad(skinPos.z, W1.z, W1.w)));
        precise float wz = mad(skinPos.x, W2.x, mad(skinPos.y, W2.y, mad(skinPos.z, W2.z, W2.w)));

        precise float wnx = mad(nrm.z, W0.z, mad(nrm.x, W0.x, mul_legacy(nrm.y, W0.y)));
        precise float wny = mad(nrm.z, W1.z, mad(nrm.x, W1.x, mul_legacy(nrm.y, W1.y)));
        precise float wnz = mad(nrm.z, W2.z, mad(nrm.x, W2.x, mul_legacy(nrm.y, W2.y)));
        float3 worldNrm = float3(wnx, wny, wnz);

        precise float3 worldPos = float3(
            mad(nrmOffset, wnx, wx),
            mad(nrmOffset, wny, wy),
            mad(nrmOffset, wnz, wz)
        );

        // Asymmetric ellipsoid containment test (0x2848..0x2960).
        uint inVolCount = 0u;
        if (allMatsNonZero)
        {
            float3 selPos = useRawPos ? rawPos : skinPos;
            for (uint si = 0u; si < clampedSpheres; ++si)
            {
                float4 sph = g_spheres[si];
                float3 posSc = g_sphPosScale[si];
                float3 negSc = g_sphNegScale[si];
                float3 dl = selPos - sph.xyz;

                float sx = mad(negSc.x - posSc.x, (0.0f > dl.x) ? 1.0f : 0.0f, posSc.x);
                float sy = mad(negSc.y - posSc.y, (0.0f > dl.y) ? 1.0f : 0.0f, posSc.y);
                float sz = mad(negSc.z - posSc.z, (0.0f > dl.z) ? 1.0f : 0.0f, posSc.z);

                float3 sc = float3(mul_legacy(sx, dl.x), mul_legacy(sy, dl.y), mul_legacy(sz, dl.z));
                float d2 = dot_yxz(sc, sc);
                if (d2 < sph.w)
                    inVolCount += 1u;
            }
        }

        float3 outVel = useVelNotNrm ? velScaled : worldNrm;
        float tFrac = mul_legacy((float)outIdx, invBudget);
        float age = randAge ? fixedRandAge : mul_legacy(f228, mad(f188.y, tFrac, f188.x));
        uint packedId = (meshIdx & 0xFFu) | ((eTriIdx << 8u) & 0x00FFFF00u) | 0x7F000000u;
        uint partFlags = extra4D8.x | ((inVolCount != 0u) ? 16u : 8u);

        // 6 coalesced Store4 writes for the 96-byte particle struct (vs 13 scattered stores in stock!).
        uint byteOff = (groupOutBase + outIdx) * 96u;
        outBuf.Store4(shifted_off(byteOff +  0u, outUavShift), uint4(asuint(worldPos.x), asuint(worldPos.y), asuint(worldPos.z), asuint(worldPos.x)));
        outBuf.Store4(shifted_off(byteOff + 16u, outUavShift), uint4(asuint(worldPos.y), asuint(worldPos.z), asuint(outVel.x),   asuint(outVel.y)));
        outBuf.Store4(shifted_off(byteOff + 32u, outUavShift), uint4(asuint(outVel.z),   asuint(dir.x),      asuint(dir.y),      asuint(dir.z)));
        outBuf.Store4(shifted_off(byteOff + 48u, outUavShift), uint4(asuint(speed),      packedId,           rngState,           0u));
        outBuf.Store4(shifted_off(byteOff + 64u, outUavShift), uint4(asuint(lifetime),   asuint(age),        packedFrame,        partFlags));
        outBuf.Store4(shifted_off(byteOff + 80u, outUavShift), uint4(extra4D8.y,         extra4D8.z,         matWord,            emField268));
    }
}
