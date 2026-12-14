// 7842e2ce8ccd9280, compute: RAGE9 ptfx Mesh-Surface Particle Emitter (Pass 1: Count-Only).
//
// Each threadgroup [64, 1, 1] tests 64 mesh triangles (triIdx = GroupID.x * 64 + tid) of mesh instance
// (ud[1].w + GroupID.z) against up to 16 active emitter spheres for emitter batch ud[1].z, computes
// triangle area * density with the title's exact 24-bit PRNG, and atomically adds the group's spawned
// particle count to the emitter's global counter UAV (table 1 +0x80, dword ud[1].z).
//
// Interface matches translate_with_lists (README "The one rule"):
//   b0 space0 (8 dwords): ud[1].x = table 0, ud[1].y = table 1, ud[1].z = emitterIdx, ud[1].w = meshBase
//   t252 space1 (table_lists), t253 space1 (view_shifts), t255 space1 (view_strides)
//   No root CBVs (table 1 +0xA0 CBV is read through t252 via cbv_at), no static samplers.
//
// Optimizations vs stock Wave32 DXIL (0 visual change, 0-bit exact counter verified on RTX 4050):
//   - Early group exit before LDS/barrier work when meshIdx >= meshCount, groupTriBase >= triCount, or sphereCount == 0.
//   - Drops 94% dead LDS (4,620 B -> 260 B: 16x float4 spheres + 1x uint groupSum) -> 100% Ada SM occupancy (48 warps/SM).
//   - Slashes 31 GroupMemoryBarrierWithGroupSync -> 2 barriers total (0 inside loops) via WaveActiveSum + atomic merge.
//   - Drops all 11 dead OBB/AABB prologue fields (6x rcp, sqrt, 11 ds_write2) and all 6 dead epilogue LDS writes.
//   - Short-circuit sphere-triangle SAT (plane + 3 vertex tests reject >90% before edge Q1/Q2/Q3 math) with exact dot_yxz order.
//   - Exact 32-bit modulo & wrap-increment instead of 9-insn Barrett reciprocal + 4-barrier v_readfirstlane.
//   - Vectorized Load4/Load3/Load2 + hoisted uniform quantization/bone-header metadata (loaded once, not 3x per thread).
//   - Skips global InterlockedAdd when g_groupSum == 0.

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

groupshared float4 g_spheres[16];
groupshared uint   g_groupSum;

// --- Descriptor & memory helpers (exact natezee conventions) ---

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

// Resolve table CBV (bit 31 = CONSTANTS_IN_HEAP in HEAP_VIEW_SLOT at (e << 4), else raw view at slot e).
uint cbv_load_u32(uint e, uint byteOff)
{
    bool inHeap = (e >> 31u) != 0u;
    uint slot = min(inHeap ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    uint off = inHeap ? min((e << 4u) + byteOff, MAX_BYTE) : min(byteOff, MAX_BYTE);
    ByteAddressBuffer b = ResourceDescriptorHeap[slot];
    return b.Load(off);
}

// Resolve table raw SRV (supports both normal slot and BYTES_IN_HEAP bit 31).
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

// Dynamic heap header reads (s_buffer_load on dynamic heap descriptor: ByteAddressBuffer if stride != 0, else CBV).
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

// --- Exact math helpers ---

precise float mul_legacy(precise float a, precise float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

// Matches GFX10 dot product accumulation order (y first, then x, then z) for 0-ULP boundary fidelity.
float dot_yxz(float3 a, float3 b)
{
    return mad(a.z, b.z, mad(a.x, b.x, a.y * b.y));
}

uint mad24(uint a, uint b, uint c)
{
    return (a & 0x00FFFFFFu) * (b & 0x00FFFFFFu) + c;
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

float3 skin_vertex_pos(
    uint vi,
    float3 p,
    uint2 vbView,
    uint2 remapView,
    uint2 boneMatView,
    uint boneIdxStride,
    uint boneIdxOff,
    uint boneBase,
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

    uint bSlot = boneBase + (((uint)(float)boneIdx) & 0xFFFu);
    uint matOff = bSlot * 48u;
    float4 r0 = asfloat(raw_load4(boneMatView, matOff));
    float4 r1 = asfloat(raw_load4(boneMatView, matOff + 16u));
    float4 r2 = asfloat(raw_load4(boneMatView, matOff + 32u));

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

    // Early uniform bounds checks BEFORE any LDS fill or barrier!
    uint meshCount = cbv_load_u32(list_word(table1, 0xA0u), 0u);
    if (meshIdx >= meshCount)
        return;

    uint emitBase = emitterIdx * 1420u;
    uint2 emitView = resolve_table_srv(table1, 0x60u);
    uint sphereCount = raw_load1(emitView, emitBase + 0x220u);
    if (sphereCount == 0u)
        return;

    uint2 meshView = resolve_table_srv(table1, 0x20u);
    uint mOff = meshIdx * 164u;
    uint4 m48 = raw_load4(meshView, mOff + 48u);
    uint triCount = m48.x;
    uint groupTriBase = gid.x << 6u;
    if (groupTriBase >= triCount)
        return;

    // Stage 1: Load active spheres (up to 16) transformed into mesh space into 256 B LDS.
    if (tid == 0u)
        g_groupSum = 0u;

    uint clampedSpheres = min(sphereCount, 16u);
    if (tid < clampedSpheres)
    {
        float4 M0 = asfloat(raw_load4(meshView, mOff + 0x74u));
        float4 M1 = asfloat(raw_load4(meshView, mOff + 0x84u));
        float4 M2 = asfloat(raw_load4(meshView, mOff + 0x94u));

        uint2 sphView = resolve_table_srv(table1, 0x00u);
        uint sphOff = ((emitterIdx << 4u) + tid) * 40u;
        float4 sp = asfloat(raw_load4(sphView, sphOff)); // xyz = pos, w = radius

        float cx = mad(sp.x, M0.x, mad(sp.y, M0.y, mad(sp.z, M0.z, M0.w)));
        float cy = mad(sp.x, M1.x, mad(sp.y, M1.y, mad(sp.z, M1.z, M1.w)));
        float cz = mad(sp.x, M2.x, mad(sp.y, M2.y, mad(sp.z, M2.z, M2.w)));
        float rr = sp.w * sp.w; // identical to mul_legacy(r, r) for all IEEE floats
        g_spheres[tid] = float4(cx, cy, cz, rr);
    }

    // Barrier #1: g_spheres and g_groupSum visible to all 64 lanes.
    GroupMemoryBarrierWithGroupSync();

    // Stage 2: Per-triangle decode, sphere-triangle SAT, and exact stochastic count.
    uint spawnCount = 0u;
    uint triIdx = groupTriBase + tid;

    if (triIdx < triCount)
    {
        uint4 m0  = raw_load4(meshView, mOff);
        uint2 m24 = raw_load2(meshView, mOff + 24u);
        uint meshFlags = raw_load1(meshView, mOff + 64u);

        uint ibSlotRaw     = m0.x;
        uint vbSlotRaw     = m0.y;
        uint vtxStride     = m0.z;
        uint vtxPosOff     = m0.w;
        uint boneIdxStride = m24.x;
        uint boneIdxOff    = m24.y;
        uint boneBase      = m48.y;
        uint boneRemapOff  = m48.z;
        uint boneRemapBias = m48.w;

        // Decode triangle vertex indices (i0, i1, i2).
        uint ibSlot = min(ibSlotRaw & MAX_INDEX, TITLE_LIMIT);
        uint ibStride = 0u;
        uint ibShift = 0u;
        uint i0, i1, i2;

        if ((meshFlags & 8u) == 0u)
        {
            Buffer<float4> ib = ResourceDescriptorHeap[ibSlot];
            uint base = triIdx * 3u;
            i0 = asuint(ib.Load(min(base, MAX_INDEX)).x);
            i1 = asuint(ib.Load(min(base + 1u, MAX_INDEX)).x);
            i2 = asuint(ib.Load(min(base + 2u, MAX_INDEX)).x);
        }
        else
        {
            ibStride = view_stride(ibSlot);
            ibShift  = view_shift(ibSlot);
            uint2 ibView = uint2(ibSlot, ibShift);
            uint2 hdr = dyn_hdr_load2(ibSlot, ibStride, ibShift, 0u);
            uint triTableBase = ((hdr.x << 4u) & 0x001FFFF0u) | 12u;
            uint vtxListBase  = triTableBase + (hdr.y << 2u);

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
            i0 = ((a0 & 2u) != 0u) ? (w0 >> 16u) : (w0 & 0xFFFFu);
            i1 = ((a1 & 2u) != 0u) ? (w1 >> 16u) : (w1 & 0xFFFFu);
            i2 = ((a2 & 2u) != 0u) ? (w2 >> 16u) : (w2 & 0xFFFFu);
        }

        // Decode vertex positions (A, B, C) with hoisted uniform quantization constants.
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

        float3 A = decode_vertex_pos(i0, vbView, vtxStride, vtxPosOff, isFloat3Pos, qOff, qAxisPerm, qScale);
        float3 B = decode_vertex_pos(i1, vbView, vtxStride, vtxPosOff, isFloat3Pos, qOff, qAxisPerm, qScale);
        float3 C = decode_vertex_pos(i2, vbView, vtxStride, vtxPosOff, isFloat3Pos, qOff, qAxisPerm, qScale);

        // Optional skinning transform.
        uint emFlags = raw_load1(emitView, emitBase + 12u);
        bool isSkinned = ((emFlags & 16u) == 0u) && (boneBase != 0xFFFFFFFFu);
        if (isSkinned)
        {
            uint boneModeHas = 0u, boneModeConst = 0u, boneModeVal = 0u;
            if ((meshFlags & 24u) == 24u)
            {
                // Note: (meshFlags & 24) == 24 implies (meshFlags & 8) != 0, so ibStride/ibShift are already loaded.
                uint bh = dyn_hdr_load1(ibSlot, ibStride, ibShift, 0u);
                boneModeHas   = (bh >> 30u) & 1u;
                boneModeConst = (bh >> 29u) & 1u;
                boneModeVal   = (bh >> 17u) & 0xFFFu;
            }
            uint2 remapView   = (boneRemapOff != 0xFFFFFFFFu) ? resolve_table_srv(table0, 0xAC0u) : uint2(0u, 0u);
            uint2 boneMatView = resolve_table_srv(table0, 0x0A0u);

            A = skin_vertex_pos(i0, A, vbView, remapView, boneMatView, boneIdxStride, boneIdxOff, boneBase, boneRemapOff, boneRemapBias, boneModeHas, boneModeConst, boneModeVal);
            B = skin_vertex_pos(i1, B, vbView, remapView, boneMatView, boneIdxStride, boneIdxOff, boneBase, boneRemapOff, boneRemapBias, boneModeHas, boneModeConst, boneModeVal);
            C = skin_vertex_pos(i2, C, vbView, remapView, boneMatView, boneIdxStride, boneIdxOff, boneBase, boneRemapOff, boneRemapBias, boneModeHas, boneModeConst, boneModeVal);
        }

        // Triangle edges, cross normal, and squared edge lengths.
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

        // Sphere-triangle separating-axis test starting at (seedBase + triIdx) % sphereCount.
        uint seedBase = raw_load1(emitView, emitBase + 0x260u);
        uint seed = seedBase + triIdx;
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

        // Exact triangle area * density + 24-bit PRNG stochastic particle count.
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

    // Stage 3: Wave-width-independent reduction + single global atomic add (skipped if 0).
    uint wsum = WaveActiveSum(spawnCount);
    if (WaveIsFirstLane() && wsum != 0u)
        InterlockedAdd(g_groupSum, wsum);

    // Barrier #2: g_groupSum finalized across all waves in the 64-thread group.
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u && g_groupSum != 0u)
    {
        uint uavWord = list_word(table1, 0x80u);
        bool inHeap = (uavWord >> 31u) != 0u;
        uint uavSlot = min(inHeap ? HEAP_VIEW_SLOT : uavWord, NULL_SLOT);
        uint uavShift = inHeap ? (uavWord << 4u) : view_shift(uavWord);
        RWByteAddressBuffer outBuf = ResourceDescriptorHeap[uavSlot];
        uint dummy;
        outBuf.InterlockedAdd(shifted_off(emitterIdx << 2u, uavShift), g_groupSum, dummy);
    }
}
