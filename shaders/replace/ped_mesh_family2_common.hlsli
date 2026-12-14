#include "view_heap_layout.hlsli"
// Shared dynamic [numthreads(128,1,1)] implementation for 6 pre-skinned pedestrian
// mesh shaders (Wave 2A Workstream B):
//   - 093c64546c55554e & ef5409053e14aa82 (PED2_VARIANT_LAYERED_F32): layered UV table, full f32 OSG1
//   - 4ee6e34d8e008c63 (PED2_VARIANT_4EE6): layered UV table, fp16 OSG1 (9 rows), no envBuf rain
//   - 41b1fbed3ee9b8ff (PED2_VARIANT_41B1): layered UV table, fp16 OSG1 (9 rows), +envBuf rain
//   - 005fe88ec1bdc0c7 (PED2_VARIANT_005F): ped fp16 OSG1 (10 rows), +envBuf +aniso +maskB +fbBuf
//   - 0979c5189155cf3f (PED2_VARIANT_0979): ped fp16 OSG1 (8 rows), compact, +fbBuf
//
// Interface (matches translated lists-mode DXIL 1:1):
//   - b0, space0: UserData (16 dwords): ud[2].x = tab0, ud[2].y = tab1, ud[3].y = meshletParam
//   - t252, space1: descriptor table slot lists
//   - t253, space1: per-slot raw buffer view byte shifts
//   - t3,   space1: vertex buffer raw SRV
//   - ResourceDescriptorHeap: raw SRVs, CBVs (as raw ByteAddressBuffer), Buffer<float4> indirect list
//
// Key optimizations vs translated (32,1,1) DXIL:
//   - [numthreads(128,1,1)] with exact SetMeshOutputCounts(vertCount, primCount) & tid >= vertCount exit
//   - Eliminates 4x software vertex loop & 128 dummy EmitIndices
//   - Checks pre-skin kill sentinel (0xFFFFFFFF) BEFORE decoding t_vb, matrices, layers, or decals
//   - Replaces 48 unrolled RawLoad3 + 144 select UV-layer table reads with 10 direct indexed loads
//   - Replaces 32x software f32->f16 bit-emulation (~1,228 IR lines) with native float16_t OSG1 outputs
//     while keeping 100% of internal math in 32-bit float (unwanted_f16_alu = 0)
//   - Preserves bit-exact unfused `precise` SV_Position summation order for DepthFunc = EQUAL invariance

#if defined(PED2_VARIANT_LAYERED_F32) || defined(PED2_VARIANT_4EE6) || defined(PED2_VARIANT_41B1)
#define PED2_IS_LAYERED 1
#else
#define PED2_IS_LAYERED 0
#endif

#if defined(PED2_VARIANT_LAYERED_F32) || defined(PED2_VARIANT_41B1) || defined(PED2_VARIANT_005F)
#define PED2_HAS_ENV 1
#else
#define PED2_HAS_ENV 0
#endif

#if !defined(PED2_VARIANT_0979)
#define PED2_HAS_ANISO 1
#else
#define PED2_HAS_ANISO 0
#endif

#if defined(PED2_VARIANT_LAYERED_F32)
#define PED2_USES_F16_IO 0
#else
#define PED2_USES_F16_IO 1
#endif

#if PED2_USES_F16_IO && defined(NATEZEE_NATIVE_F16_IO)
#define IO_F16_1 float16_t
#define IO_F16_2 float16_t2
#define IO_F16_3 float16_t3
#define IO_F16_4 float16_t4
#else
#define IO_F16_1 float
#define IO_F16_2 float2
#define IO_F16_3 float3
#define IO_F16_4 float4
#endif

cbuffer UserData : register(b0, space0)
{
    uint4 ud[4];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);
ByteAddressBuffer t_vb     : register(t3,   space1);

static const uint VIEW_TITLE_LIMIT = TITLE_LIMIT;
static const uint NULL_VIEW_SLOT   = NULL_SLOT;
static const uint SHIFT_MAX_SLOT   = 2097151u;
static const uint RAW_MAX_OFFSET   = 2147483584u;

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

uint2 table_word2(uint table_base, uint byte_off)
{
    return t_tables.Load2(((table_base + byte_off) >> 5u) << 2u);
}

uint4 table_word4(uint table_base, uint byte_off)
{
    return t_tables.Load4(((table_base + byte_off) >> 5u) << 2u);
}

ByteAddressBuffer open_raw_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    return ResourceDescriptorHeap[slot];
}

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    return open_raw_word(table_word(table_base, byte_off), base_off);
}

ByteAddressBuffer open_cbv_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    return ResourceDescriptorHeap[slot];
}

ByteAddressBuffer open_cbv(uint table_base, uint byte_off, out uint base_off)
{
    return open_cbv_word(table_word(table_base, byte_off), base_off);
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min(max(off, sum), RAW_MAX_OFFSET);
}

uint raw_off_simple(uint base_off, uint off)
{
    return min(base_off + off, RAW_MAX_OFFSET);
}

uint vb_attr_off(uint desc, uint vIdx)
{
    uint stride = (desc >> 3u) & 60u;
    uint base   = (desc >> 7u) & 33554428u;
    return stride * vIdx + base;
}

float3 cross_mad(float3 a, float3 b)
{
    return mad(a.yzx, b.zxy, -(a.zxy * b.yzx));
}

float2 load_uv(uint desc, uint vIdx, float uvScale)
{
    uint off = vb_attr_off(desc, vIdx);
    [branch]
    if ((desc & 15u) == 2u)
    {
        return t_vb.Load<float2>(off);
    }
    uint packed = t_vb.Load(off);
    int su = int(packed << 16u) >> 16;
    int sv = int(packed) >> 16;
    float fu = max(float(su) * (1.0f / 32767.0f), -1.0f);
    float fv = max(float(sv) * (1.0f / 32767.0f), -1.0f);
    return float2(fu, fv) * uvScale;
}

float3 oct_decode_norm(float ox, float oy)
{
    float oz = 1.0f - abs(ox) - abs(oy);
    float t  = saturate(-oz);
    float nx = ox + ((ox >= 0.0f) ? -t : t);
    float ny = oy + ((oy >= 0.0f) ? -t : t);
    return normalize(float3(nx, ny, oz));
}

void decode_packed_nt(uint w, out float3 outN, out float3 outT, out float outSign)
{
    outSign = (((w >> 30u) & 1u) != 0u) ? -1.0f : 1.0f;
    [branch]
    if ((w & 0x80000000u) != 0u)
    {
        float ox = mad(2.0f / 1023.0f, float(w & 1023u), -1.0f);
        float oy = mad(2.0f / 1023.0f, float((w >> 10u) & 1023u), -1.0f);
        outN = oct_decode_norm(ox, oy);

        float angle = mad(float((w >> 20u) & 1023u), 0.00614192151f, -3.14159274f);
        float sinA, cosA;
        sincos(angle, sinA, cosA);

        float s     = (outN.z >= 0.0f) ? 1.0f : -1.0f;
        float a     = 1.0f / (outN.z + s);
        float sNx   = s * outN.x;
        float aNxNy = a * outN.x * outN.y;
        float b1x   = mad(a * outN.x, sNx, -1.0f);
        float b1y   = s * aNxNy;
        float b2y   = mad(a * outN.y, outN.y, -s);

        outT = float3(
            mad(b1x, cosA, -(aNxNy  * sinA)),
            mad(b1y, cosA, -(b2y    * sinA)),
            mad(sNx, cosA, -(outN.y * sinA)));
    }
    else
    {
        float ox = mad(2.0f / 255.0f, float(w & 255u), -1.0f);
        float oy = mad(2.0f / 255.0f, float((w >> 8u) & 255u), -1.0f);
        outN = oct_decode_norm(ox, oy);

        float tx = mad(2.0f / 127.0f, float((w >> 16u) & 127u), -1.0f);
        float ty = mad(2.0f / 127.0f, float((w >> 23u) & 127u), -1.0f);
        outT = oct_decode_norm(tx, ty);
    }
}

float3 decode_skin_pos_24_24_16(uint2 w)
{
    uint ux = w.x >> 8u;
    uint uy = (w.x & 255u) | ((w.y & 65535u) << 8u);
    uint uz = w.y >> 16u;
    precise float px = 3.57627897e-07f * float(ux);
    precise float py = 3.57627897e-07f * float(uy);
    precise float pz = 9.15541314e-05f * float(uz);
    precise float rx = px + (-3.0f);
    precise float ry = py + (-3.0f);
    precise float rz = pz + (-3.0f);
    return float3(rx, ry, rz);
}

float3 decode_skin_pos_10_10_10(uint w)
{
    float3 u = float3(float(w & 1023u), float((w >> 10u) & 1023u), float((w >> 20u) & 1023u));
    precise float3 t  = (1.0f / 1023.0f) * u;
    precise float3 t2 = t + t;
    precise float3 p  = 3.0f * t2;
    precise float3 r  = p + (-3.0f);
    return r;
}

float2 apply_decal_xform(ByteAddressBuffer decalBuf, uint decalBase, uint entryOff, float2 srcUV)
{
    uint flags = decalBuf.Load(raw_off(decalBase, entryOff + 80u));
    [branch]
    if ((flags & 256u) == 0u)
    {
        return srcUV;
    }

    float3 r0 = decalBuf.Load<float3>(raw_off(decalBase, entryOff + 20u));
    float3 r1 = decalBuf.Load<float3>(raw_off(decalBase, entryOff + 36u));
    return float2(
        mad(r0.y, srcUV.y, mad(r0.x, srcUV.x, r0.z)),
        mad(r1.y, srcUV.y, mad(r1.x, srcUV.x, r1.z)));
}

#if PED2_IS_LAYERED
float eval_uv_layer(ByteAddressBuffer buf, uint baseOff, uint entryOff, float2 uv)
{
    float3 r = buf.Load<float3>(raw_off(baseOff, entryOff));
    return mad(r.y, uv.y, mad(r.x, uv.x, r.z));
}
#endif

// Output signatures matching console OSG1 (register, mask, format, interp) 1:1.
#if defined(PED2_VARIANT_LAYERED_F32)
struct VertexOut
{
    float4 pos  : SV_Position;                // r0.xyzw
    float4 tc0  : TEXCOORD0;                  // r1.xyzw
    float4 tc1  : TEXCOORD1;                  // r2.xyzw
    float4 tc2  : TEXCOORD2;                  // r3.xyzw
    float4 tc3  : TEXCOORD3;                  // r4.xyzw
    float3 tc4  : TEXCOORD4;                  // r5.xyz
    float  tc7  : TEXCOORD7;                  // r5.w
    float3 tc5  : TEXCOORD5;                  // r6.xyz
    float  tc8  : TEXCOORD8;                  // r6.w
    float3 tc6  : TEXCOORD6;                  // r7.xyz
    float  tc14 : TEXCOORD14;                 // r7.w
    float4 tc11 : TEXCOORD11;                 // r8.xyzw
    float3 tc12 : TEXCOORD12;                 // r9.xyz
    float  tc15 : TEXCOORD15;                 // r9.w
    float3 tc13 : TEXCOORD13;                 // r10.xyz
    float  tc16 : TEXCOORD16;                 // r10.w
    float4 tc17 : TEXCOORD17;                 // r11.xyzw
    float4 tc18 : TEXCOORD18;                 // r12.xyzw
    float3 tc19 : TEXCOORD19;                 // r13.xyz
    nointerpolation uint col0 : COLOR0;       // r14.x
};
#elif defined(PED2_VARIANT_4EE6) || defined(PED2_VARIANT_41B1)
struct VertexOut
{
    float4   pos  : SV_Position;              // r0.xyzw  (f32)
    float4   tc0  : TEXCOORD0;                // r1.xyzw  (f32)
    IO_F16_4 tc1  : TEXCOORD1;                // r2.xyzw  (fp16)
    IO_F16_4 tc2  : TEXCOORD2;                // r3.xyzw  (fp16)
    IO_F16_3 tc4  : TEXCOORD4;                // r4.xyz   (fp16)
    IO_F16_4 tc3  : TEXCOORD3;                // r5.xyzw  (fp16)
    IO_F16_4 tc5  : TEXCOORD5;                // r6.xyzw  (fp16)
    IO_F16_2 tc7  : TEXCOORD7;                // r7.xy    (fp16)
    float4   tc8  : TEXCOORD8;                // r8.xyzw  (f32)
    IO_F16_3 tc9  : TEXCOORD9;                // r9.xyz   (fp16)
    IO_F16_3 tc11 : TEXCOORD11;               // r10.xyz  (fp16)
    float3   tc13 : TEXCOORD13;               // r11.xyz  (f32)
    float4   tc14 : TEXCOORD14;               // r12.xyzw (f32)
    IO_F16_4 tc15 : TEXCOORD15;               // r13.xyzw (fp16)
    nointerpolation uint col0 : COLOR0;       // r14.x    (uint)
};
#elif defined(PED2_VARIANT_005F)
struct VertexOut
{
    float4   pos  : SV_Position;              // r0.xyzw  (f32)
    float4   tc0  : TEXCOORD0;                // r1.xyzw  (f32)
    IO_F16_4 tc1  : TEXCOORD1;                // r2.xyzw  (fp16)
    IO_F16_4 tc2  : TEXCOORD2;                // r3.xyzw  (fp16)
    IO_F16_3 tc4  : TEXCOORD4;                // r4.xyz   (fp16)
    IO_F16_1 tc6  : TEXCOORD6;                // r4.w     (fp16)
    IO_F16_4 tc3  : TEXCOORD3;                // r5.xyzw  (fp16)
    IO_F16_4 tc5  : TEXCOORD5;                // r6.xyzw  (fp16)
    IO_F16_2 tc7  : TEXCOORD7;                // r7.xy    (fp16)
    float4   tc8  : TEXCOORD8;                // r8.xyzw  (f32)
    IO_F16_3 tc9  : TEXCOORD9;                // r9.xyz   (fp16)
    IO_F16_3 tc11 : TEXCOORD11;               // r10.xyz  (fp16)
    float3   tc13 : TEXCOORD13;               // r11.xyz  (f32)
    IO_F16_4 tc15 : TEXCOORD15;               // r12.xyzw (fp16)
};
#elif defined(PED2_VARIANT_0979)
struct VertexOut
{
    float4   pos  : SV_Position;              // r0.xyzw  (f32)
    float4   tc0  : TEXCOORD0;                // r1.xyzw  (f32)
    IO_F16_4 tc1  : TEXCOORD1;                // r2.xyzw  (fp16)
    IO_F16_4 tc2  : TEXCOORD2;                // r3.xyzw  (fp16)
    IO_F16_3 tc4  : TEXCOORD4;                // r4.xyz   (fp16)
    IO_F16_4 tc3  : TEXCOORD3;                // r5.xyzw  (fp16)
    IO_F16_4 tc5  : TEXCOORD5;                // r6.xyzw  (fp16)
    IO_F16_2 tc7  : TEXCOORD7;                // r7.xy    (fp16)
    float4   tc8  : TEXCOORD8;                // r8.xyzw  (f32)
    IO_F16_3 tc9  : TEXCOORD9;                // r9.xyz   (fp16)
    float3   tc13 : TEXCOORD13;               // r10.xyz  (f32)
    IO_F16_4 tc15 : TEXCOORD15;               // r11.xyzw (fp16)
};
#endif

[OutputTopology("triangle")]
[numthreads(128, 1, 1)]
void main(
    uint tid : SV_GroupIndex,
    uint3 groupId : SV_GroupID,
    out vertices VertexOut verts[128],
    out indices uint3 tris[128])
{
    const uint tab0         = ud[2].x;
    const uint tab1         = ud[2].y;
    const uint meshletParam = ud[3].y;
    const uint gid          = groupId.x & 33554431u;

    uint meshletBase;
#if PED2_IS_LAYERED
    ByteAddressBuffer meshletBuf = open_raw(tab1, 96u, meshletBase);
#else
    ByteAddressBuffer meshletBuf = open_raw(tab1, 128u, meshletBase);
#endif
    uint2 meshHeader = meshletBuf.Load2(meshletBase);

    uint meshletIdx;
    [branch]
    if ((meshletParam & 0x10000000u) != 0u)
    {
        uint listSlot = min(meshletParam & 1023u, VIEW_TITLE_LIMIT);
        uint listIdx  = ((meshletParam >> 6u) & 2097136u) + gid;
        Buffer<float4> indBuf = ResourceDescriptorHeap[listSlot];
        meshletIdx = WaveReadLaneFirst(asuint(indBuf.Load(listIdx).x)) & 65535u;
    }
    else
    {
        uint meshletCount = meshHeader.x & 131071u;
        meshletIdx = (gid < meshletCount) ? gid : 0u;
    }

    uint2 mDesc = meshletBuf.Load2(raw_off_simple(meshletBase, (meshletIdx << 4u) | 12u));
    const uint vertCount = (mDesc.x & 127u) + 1u;
    const uint primCount = ((mDesc.x >> 7u) & 127u) + 1u;
    const uint dataBase  = ((meshHeader.x << 4u) & 2097136u) | 12u;

    SetMeshOutputCounts(vertCount, primCount);

    // Emit triangle indices first to release primitive registers before vertex shading.
    if (tid < primCount)
    {
        uint triStart  = ((mDesc.x << 1u) & 65536u) | (mDesc.y >> 16u);
        uint triByte   = dataBase + ((triStart + tid) << 2u);
        uint packedTri = meshletBuf.Load(raw_off_simple(meshletBase, triByte));
        uint3 tri = uint3(packedTri & 127u, (packedTri >> 7u) & 127u, (packedTri >> 14u) & 127u);
        bool oob = (tri.x >= vertCount) || (tri.y >= vertCount) || (tri.z >= vertCount);
        tris[tid] = oob ? uint3(0u, 0u, 0u) : tri;
    }

    if (tid >= vertCount)
    {
        return;
    }

    // Fetch 16-bit vertex index from the meshlet vertex index stream.
    uint vertStart  = ((mDesc.x << 2u) & 65536u) | (mDesc.y & 65535u);
    uint idxByteOff = dataBase + (meshHeader.y << 2u) + (vertStart << 1u) + (tid << 1u);
    uint idxWord    = meshletBuf.Load(raw_off_simple(meshletBase, idxByteOff & 0x7FFFFFFCu));
    uint vIdx       = ((idxByteOff & 2u) != 0u) ? (idxWord >> 16u) : (idxWord & 65535u);

    // Coalesce tab1+0 (drawBuf) and tab1+32 (instIdBuf) descriptor words into one Load2.
    uint2 tab1_0_32 = table_word2(tab1, 0u);
    uint drawBase;
    ByteAddressBuffer drawBuf = open_raw_word(tab1_0_32.x, drawBase);
    uint4 draw72       = drawBuf.Load4(drawBase + 72u);
    uint  decalSlotIdx = draw72.x;
    uint  preSkinInfo  = draw72.w;

    // Open the selected pre-skinned vertex buffer ONCE (tab0 + 2688 vs tab0 + 1056).
    bool useBufB  = (preSkinInfo & 0x03000000u) != 0u;
    uint skinOff0 = (preSkinInfo << 4u) & 0x0FFFFFF0u;
    uint skinBase;
    ByteAddressBuffer skinBuf = open_raw(tab0, useBufB ? 2688u : 1056u, skinBase);

    bool fmtHi      = ((preSkinInfo >> 29u) & 1u) != 0u;
    bool fmtMid     = ((preSkinInfo >> 28u) & 1u) != 0u;
    bool hasPrevPos = ((preSkinInfo >> 30u) & 1u) != 0u;
    uint posStride  = fmtHi ? 12u : (fmtMid ? 4u : 8u);
    uint prevStride = hasPrevPos ? (posStride + 4u) : 0u;

    // Decode current pre-skinned position and check for culled/killed sentinel FIRST.
    uint curOff = skinOff0 + 32u + posStride * vIdx;
    float3 curPos;
    bool killed;
    [branch]
    if (fmtHi)
    {
        uint3 w = skinBuf.Load3(raw_off(skinBase, curOff));
        killed = (w.x & w.y & w.z) == 0xFFFFFFFFu;
        curPos = asfloat(w);
    }
    else if (fmtMid)
    {
        uint w = skinBuf.Load(raw_off(skinBase, curOff));
        killed = (w == 0xFFFFFFFFu);
        curPos = decode_skin_pos_10_10_10(w);
    }
    else
    {
        uint2 w = skinBuf.Load2(raw_off(skinBase, curOff));
        killed = (w.x & w.y) == 0xFFFFFFFFu;
        curPos = decode_skin_pos_24_24_16(w);
    }

    [branch]
    if (killed)
    {
        VertexOut deadV = (VertexOut)0;
        deadV.pos = float4(0.0f, 0.0f, -1.0f, 1.0f);
        verts[tid] = deadV;
        return;
    }

    // Coalesced fetch of pre-skinned packed normal/tangent (+0) and previous position (+4).
    uint skinVertCount = skinBuf.Load(raw_off_simple(skinBase, skinOff0));
    uint prevOff       = skinOff0 + 32u + posStride * skinVertCount + prevStride * vIdx;
    uint prevNTWord;
    float3 prevPos;
    [branch]
    if (fmtHi)
    {
        uint4 p = skinBuf.Load4(raw_off(skinBase, prevOff));
        prevNTWord = p.x;
        prevPos    = asfloat(p.yzw);
    }
    else if (fmtMid)
    {
        uint2 p = skinBuf.Load2(raw_off(skinBase, prevOff));
        prevNTWord = p.x;
        prevPos    = decode_skin_pos_10_10_10(p.y);
    }
    else
    {
        uint3 p = skinBuf.Load3(raw_off(skinBase, prevOff));
        prevNTWord = p.x;
        prevPos    = decode_skin_pos_24_24_16(p.yz);
    }

    float3 skinN, skinT;
    float  skinBSign;
    decode_packed_nt(prevNTWord, skinN, skinT, skinBSign);

    // Vertex buffer descriptors and quantization bounds from t_vb.
    uint4  vbDesc0  = t_vb.Load4(0u);
    float4 quantMin = t_vb.Load<float4>(96u);
    float4 quantScl = t_vb.Load<float4>(112u);
    uint   swizMode = asuint(quantMin.w);
    float  uvScale  = quantScl.w;

    // Decode bind-pose quantized local position (24-24-16 across 2 dwords).
    uint2 posRaw = t_vb.Load2(vb_attr_off(vbDesc0.x, vIdx));
    float decX   = mad(float(posRaw.x >> 8u),                                 quantScl.x, quantMin.x);
    float decY   = mad(float((posRaw.x & 255u) | ((posRaw.y & 65535u) << 8u)), quantScl.y, quantMin.y);
    float decZ   = mad(float(posRaw.y >> 16u),                                quantScl.z, quantMin.z);

    float3 localP;
    if (swizMode == 0u)
    {
        localP = float3(decZ, decY, decX);
    }
    else if (swizMode == 1u)
    {
        localP = float3(decY, decZ, decX);
    }
    else
    {
        localP = float3(decX, decY, decZ);
    }

    // Decode vertex colour 0 (attribute 1).
    uint colOff = vb_attr_off(vbDesc0.y, vIdx);
    float3 col0;
    [branch]
    if ((vbDesc0.y & 15u) == 6u)
    {
        uint c = t_vb.Load(colOff);
        col0 = float3(float(c & 255u), float((c >> 8u) & 255u), float((c >> 16u) & 255u)) * (1.0f / 255.0f);
    }
    else
    {
        col0 = t_vb.Load<float3>(colOff);
    }

    // Decode UVs and optional masks / aniso descriptors from t_vb.
    float2 uv0 = load_uv(vbDesc0.w, vIdx, uvScale);
    float2 uv1 = load_uv(t_vb.Load(16u), vIdx, uvScale);

#if defined(PED2_VARIANT_005F)
    uint4  vbDesc48 = t_vb.Load4(48u);
    float  maskA_w  = float(t_vb.Load(vb_attr_off(vbDesc48.x, vIdx)) >> 24u) * (1.0f / 255.0f);
    float  maskB_z  = float((t_vb.Load(vb_attr_off(vbDesc48.y, vIdx)) >> 16u) & 255u) * (1.0f / 255.0f);
    float2 uv2      = load_uv(vbDesc48.z, vIdx, uvScale);
    float2 uv3      = load_uv(vbDesc48.w, vIdx, uvScale);
    uint   anisoDesc = t_vb.Load(72u);
#elif defined(PED2_VARIANT_0979)
    uint2  vbDesc56 = t_vb.Load2(56u);
    float2 uv2      = load_uv(vbDesc56.x, vIdx, uvScale);
    float2 uv3      = load_uv(vbDesc56.y, vIdx, uvScale);
#elif defined(PED2_VARIANT_4EE6)
    uint2  vbDesc56  = t_vb.Load2(56u);
    float2 uv2       = load_uv(vbDesc56.x, vIdx, uvScale);
    float2 uv3       = load_uv(vbDesc56.y, vIdx, uvScale);
    uint   anisoDesc = t_vb.Load(44u);
#else
    // PED2_VARIANT_LAYERED_F32 & PED2_VARIANT_41B1
    uint2  vbDesc44  = t_vb.Load2(44u);
    uint   anisoDesc = vbDesc44.x;
    float  maskA_w   = float(t_vb.Load(vb_attr_off(vbDesc44.y, vIdx)) >> 24u) * (1.0f / 255.0f);
    uint2  vbDesc56  = t_vb.Load2(56u);
    float2 uv2       = load_uv(vbDesc56.x, vIdx, uvScale);
    float2 uv3       = load_uv(vbDesc56.y, vIdx, uvScale);
#endif

    // Bind-pose normal/tangent & anisotropic direction.
    uint bindNTWord = t_vb.Load(vb_attr_off(vbDesc0.z, vIdx));
#if PED2_HAS_ANISO
    float3 bindN, bindT;
    float  bindBSign;
    decode_packed_nt(bindNTWord, bindN, bindT, bindBSign);

    uint anisoWord = t_vb.Load(vb_attr_off(anisoDesc, vIdx));
    float4 anisoDir = float4(
        mad(float(anisoWord & 1023u),          2.0f / 1023.0f, -1.0f),
        mad(float((anisoWord >> 10u) & 1023u), 2.0f / 1023.0f, -1.0f),
        mad(float((anisoWord >> 20u) & 1023u), 2.0f / 1023.0f, -1.0f),
        mad(float(anisoWord >> 30u),           2.0f / 3.0f,    -1.0f));
#else
    float bindBSign = (((bindNTWord >> 30u) & 1u) != 0u) ? -1.0f : 1.0f;
#endif

    // Open transform, velocity, and camera buffers (coalesced table loads).
#if PED2_IS_LAYERED
    // tab1 + 128..224: velBuf (+128), xformBuf (+160), camBuf (+192), cbMat (+224)
    uint4 tab1_128_224 = table_word4(tab1, 128u);
    uint xformBase;
    ByteAddressBuffer xformBuf = open_raw_word(tab1_128_224.y, xformBase);
    uint camBase;
    ByteAddressBuffer camBuf   = open_cbv_word(tab1_128_224.z, camBase);
    uint velBase;
    ByteAddressBuffer velBuf   = open_raw_word(tab1_128_224.x, velBase);
#else
    // tab1 + 192..224: velBuf (+192), xformBuf (+224); tab1 + 320: camBuf
    uint2 tab1_192_224 = table_word2(tab1, 192u);
    uint xformBase;
    ByteAddressBuffer xformBuf = open_raw_word(tab1_192_224.y, xformBase);
    uint camBase;
    ByteAddressBuffer camBuf   = open_cbv(tab1, 320u, camBase);
    uint velBase;
    ByteAddressBuffer velBuf   = open_raw_word(tab1_192_224.x, velBase);
#endif

    float3 curM0  = xformBuf.Load<float3>(xformBase +   0u);
    float3 curM1  = xformBuf.Load<float3>(xformBase +  16u);
    float3 curM2  = xformBuf.Load<float3>(xformBase +  32u);
    float3 curM3  = xformBuf.Load<float3>(xformBase +  48u);
    float3 prevM0 = xformBuf.Load<float3>(xformBase +  64u);
    float3 prevM1 = xformBuf.Load<float3>(xformBase +  80u);
    float3 prevM2 = xformBuf.Load<float3>(xformBase +  96u);
    float3 prevM3 = xformBuf.Load<float3>(xformBase + 112u);

    // Exact bit-invariant `SV_Position` path matching the depth-prepass mesh shader:
    //   svWorldPos = sw0 + (sw1 + (curM3 + sw2))
    //   clipPos    = vp3 + (cp2 + (cp1 + cp0))
    precise float3 sw0 = curM0 * curPos.x;
    precise float3 sw1 = curM1 * curPos.y;
    precise float3 sw2 = curM2 * curPos.z;
    precise float3 swA = curM3 + sw2;
    precise float3 swB = sw1 + swA;
    precise float3 svWorldPos = sw0 + swB;

    float3 worldPos     = curM3 + mad(curM2, curPos.z, mad(curM1, curPos.y, curM0 * curPos.x));
    float3 prevWorldPos = mad(prevM2, prevPos.z, mad(prevM1, prevPos.y, mad(prevM0, prevPos.x, prevM3)));
    float3 worldN       = mad(curM2,  skinN.z,   mad(curM1,  skinN.y,   curM0 * skinN.x));
    float3 worldT       = mad(curM2,  skinT.z,   mad(curM1,  skinT.y,   curM0 * skinT.x));

#if defined(PED2_VARIANT_LAYERED_F32)
    float3 worldB = cross_mad(worldT, worldN) * skinBSign;
    float3 bindB  = cross_mad(bindT, bindN) * bindBSign;
    float  tDot   = dot(anisoDir.xyz, bindT);
    float  bDot   = dot(anisoDir.xyz, bindB);
    float3 tAniso = normalize(mad(bDot, worldB, tDot * worldT));
    float3 bAniso = cross_mad(tAniso, worldN) * anisoDir.w;
#elif PED2_HAS_ANISO
    float3 bindB_raw = cross_mad(bindT, bindN);
    float  tDot      = dot(anisoDir.xyz, bindT);
    float  bDotRaw   = dot(anisoDir.xyz, bindB_raw);
#endif

    float4 vp0  = camBuf.Load<float4>(camBase + 352u);
    float4 vp1  = camBuf.Load<float4>(camBase + 368u);
    float4 vp2  = camBuf.Load<float4>(camBase + 384u);
    float4 vp3  = camBuf.Load<float4>(camBase + 400u);
    float4 pvp0 = camBuf.Load<float4>(camBase + 416u);
    float4 pvp1 = camBuf.Load<float4>(camBase + 432u);
    float4 pvp2 = camBuf.Load<float4>(camBase + 448u);
    float4 pvp3 = camBuf.Load<float4>(camBase + 464u);

    precise float4 cp0 = vp0 * svWorldPos.x;
    precise float4 cp1 = vp1 * svWorldPos.y;
    precise float4 cp2 = vp2 * svWorldPos.z;
    precise float4 cpA = cp1 + cp0;
    precise float4 cpB = cp2 + cpA;
    precise float4 clipPos = vp3 + cpB;

    float3 prevClipXYW = mad(pvp2.xyw, prevWorldPos.z, mad(pvp1.xyw, prevWorldPos.y, mad(pvp0.xyw, prevWorldPos.x, pvp3.xyw)));
    float2 velScale    = velBuf.Load<float2>(velBase + 68u);
    float  velX        = velScale.x * (0.5f * prevClipXYW.x);
    float  velY        = velScale.y * (-0.5f * prevClipXYW.y);
    float  prevW       = prevClipXYW.z;

    // Instance metadata -> ped index, decal map row index, and (for layered) mask bit.
    uint instIdBase;
    ByteAddressBuffer instIdBuf = open_raw_word(tab1_0_32.y, instIdBase);
#if PED2_IS_LAYERED
    uint2 inst20_24 = instIdBuf.Load2(instIdBase + 20u);
    uint  instIdx   = inst20_24.x;
    uint  layerBit  = 1u << ((inst20_24.y + 1u) & 31u);
#else
    uint  instIdx   = instIdBuf.Load(instIdBase + 20u);
#endif
    uint instOff = instIdx * 48u;

    uint instMetaBase;
    ByteAddressBuffer instMetaBuf = open_raw(tab0, 2848u, instMetaBase);
    uint decalBaseIdx = instMetaBuf.Load(raw_off(instMetaBase, instOff +  4u)) & 65535u;
    uint pedIdx       = instMetaBuf.Load(raw_off(instMetaBase, instOff + 28u)) >> 16u;

    // Ped state wetness, sweat/wrinkle, and secondary height mask (tab0 + 32, stride 416).
    uint pedBase;
    ByteAddressBuffer pedBuf = open_raw(tab0, 32u, pedBase);
    uint   pedOff = pedIdx * 416u;
    float4 ped0   = pedBuf.Load<float4>(raw_off_simple(pedBase, pedOff));
    uint   ped16  = pedBuf.Load(raw_off_simple(pedBase, pedOff + 16u));
    float  ped76  = pedBuf.Load<float>(raw_off_simple(pedBase, pedOff +  76u));
#if PED2_HAS_ENV
    float  ped108 = pedBuf.Load<float>(raw_off_simple(pedBase, pedOff + 108u));
#endif
    uint   ped364 = pedBuf.Load(raw_off_simple(pedBase, pedOff + 364u));
    float  ped400 = pedBuf.Load<float>(raw_off_simple(pedBase, pedOff + 400u));

    float invRange = 1.0f / ped76;
    float h0       = (ped0.w >= 0.0f) ? localP.z : 0.0f;
    float ped0x    = asfloat(asuint(ped0.x) & ~1u);
    float tLow0    = saturate((h0 - ped0x) * invRange);
    float tHi0     = saturate(mad(-(h0 - ped0.y), invRange, 1.0f));
    float wet0     = mad(tLow0, ped0.w - ped0.z, ped0.z) * tHi0;
    float wetAbs   = abs(max(ped400, wet0));

    float sweatA = 0.0f;
    float sweatB = 0.0f;
#if PED2_IS_LAYERED
    static const uint SWEAT_FLAG = 2u;
    static const uint SWEAT_OFF  = 240u;
#else
    static const uint SWEAT_FLAG = 32u;
    static const uint SWEAT_OFF  = 256u;
#endif
    [branch]
    if ((ped364 & SWEAT_FLAG) != 0u)
    {
        float pedSweat = pedBuf.Load<float>(raw_off_simple(pedBase, pedOff + SWEAT_OFF));
        float ped352   = pedBuf.Load<float>(raw_off_simple(pedBase, pedOff + 352u));
        float sA = saturate(pedSweat * saturate((col0.x - 0.25f)    * 1.4545455f));
        float sB = saturate(pedSweat * saturate((col0.x - 0.03125f) * 4.57142878f));
        sweatA = saturate(mad(-ped352, wetAbs, sA));
        sweatB = saturate(mad(-ped352, wetAbs, sB));
    }

    // Global rain/wetness modulation (tab0 + 1760).
#if defined(PED2_VARIANT_005F)
    uint envBase;
    ByteAddressBuffer envBuf = open_raw(tab0, 1760u, envBase);
    float2 env1452  = envBuf.Load<float2>(envBase + 1452u);
    float  env1484  = envBuf.Load<float>(envBase + 1484u);
    float  rainMask = saturate(mad(env1452.x, ped108, env1452.y));
    float  maskFac  = mad(env1484, 1.0f - maskA_w, maskA_w);
    float  wetOut0  = max(wetAbs, maskFac * rainMask);
    float  wetOut1  = max(wetAbs, rainMask);
#elif defined(PED2_VARIANT_LAYERED_F32) || defined(PED2_VARIANT_41B1)
    uint envBase;
    ByteAddressBuffer envBuf = open_raw(tab0, 1760u, envBase);
    float2 env1444  = envBuf.Load<float2>(envBase + 1444u);
    float  rainMask = saturate(mad(env1444.x, ped108, env1444.y));
    float  wetOutN  = max(wetAbs, rainMask * maskA_w);
#elif defined(PED2_VARIANT_4EE6)
    float  wetOutN  = wetAbs;
#else
    // PED2_VARIANT_0979
    float  wetOut0  = wetAbs;
    float  wetOut1  = wetAbs;
#endif

    // Secondary packed height wetness (ped16 bytes -> tc3.w).
    float b0    = float(ped16 & 255u);
    float b1    = float((ped16 >>  8u) & 255u);
    float b2    = float((ped16 >> 16u) & 255u);
    float b3    = float(ped16 >> 24u);
    float p2    = mad(-2.0f / 255.0f, b2, 1.0f);
    float p3    = mad(-2.0f / 255.0f, b3, 1.0f);
    float tLow1 = saturate((p2 + localP.z) * invRange);
    float tHi1  = saturate(mad(-(p3 + localP.z), invRange, 1.0f));
    float w1    = mad(tLow1, b1 - b0, b0);
    float tc3_w = (abs(w1) * (1.0f / 255.0f)) * abs(tHi1);

#if PED2_IS_LAYERED
    // Layered UV transforms: replaces 48 unrolled RawLoad3 + 144 selects with 10 direct indexed loads!
    uint   layerIdx  = min(7u, uint(63.0f * col0.y));
    uint   cbMatBase;
    ByteAddressBuffer cbMat = open_cbv_word(tab1_128_224.w, cbMatBase);
    uint   matOff    = cbMat.Load(raw_off_simple(cbMatBase, 28u));

    uint uvLayerBase;
    ByteAddressBuffer uvLayerBuf = open_raw(tab0, 640u, uvLayerBase);
    uint layerSkipMask = uvLayerBuf.Load(raw_off(uvLayerBase, matOff + 3600u));

    float2 layerUV0 = uv1;
    float4 layerUV12 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 layerUV34 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    [branch]
    if ((layerSkipMask & layerBit) == 0u)
    {
        uint eBase = matOff + (layerIdx << 4u);
        layerUV0.x  = eval_uv_layer(uvLayerBuf, uvLayerBase, eBase +  528u, uv1);
        layerUV0.y  = eval_uv_layer(uvLayerBuf, uvLayerBase, eBase +  656u, uv1);
        layerUV12.x = eval_uv_layer(uvLayerBuf, uvLayerBase, eBase +  784u, uv1);
        layerUV12.y = eval_uv_layer(uvLayerBuf, uvLayerBase, eBase +  912u, uv1);
        layerUV12.z = eval_uv_layer(uvLayerBuf, uvLayerBase, eBase + 1040u, uv1);
        layerUV12.w = eval_uv_layer(uvLayerBuf, uvLayerBase, eBase + 1168u, uv1);
        layerUV34.x = eval_uv_layer(uvLayerBuf, uvLayerBase, eBase + 1296u, uv1);
        layerUV34.y = eval_uv_layer(uvLayerBuf, uvLayerBase, eBase + 1424u, uv1);
        layerUV34.z = eval_uv_layer(uvLayerBuf, uvLayerBase, eBase + 1552u, uv1);
        layerUV34.w = eval_uv_layer(uvLayerBuf, uvLayerBase, eBase + 1680u, uv1);
    }
#endif

    // Decal lookup (tab0 + 2624 map, tab0 + 768 entries; optional fbBuf on 005F/0979).
    uint decalMapBase;
    ByteAddressBuffer decalMapBuf = open_raw(tab0, 2624u, decalMapBase);
    uint mapRowBase = decalBaseIdx << 8u;
    int  decalIdx   = asint(decalMapBuf.Load(raw_off(decalMapBase, mapRowBase + (decalSlotIdx << 2u))));

#if !PED2_IS_LAYERED
    [branch]
    if (decalIdx < 0)
    {
        uint fbBase;
#if defined(PED2_VARIANT_0979)
        ByteAddressBuffer fbBuf = open_cbv(tab1, 384u, fbBase);
#else
        ByteAddressBuffer fbBuf = open_cbv(tab1, 416u, fbBase);
#endif
        uint fbSlot = (fbBuf.Load(raw_off_simple(fbBase, 8u)) >> 16u) & 255u;
        [branch]
        if (fbSlot != 255u)
        {
            decalIdx = asint(decalMapBuf.Load(raw_off_simple(decalMapBase, mapRowBase + (fbSlot << 2u))));
        }
        decalIdx = WaveReadLaneFirst(decalIdx);
    }
#endif

    float2 decalUV0 = float2(0.0f, 0.0f);
    float2 decalUV1 = float2(0.0f, 0.0f);
    [branch]
    if (decalIdx >= 0)
    {
        uint decalBase;
        ByteAddressBuffer decalBuf = open_raw(tab0, 768u, decalBase);
        uint entry0 = uint(decalIdx) * 100u;
        uint entry1 = entry0 + 100u;

        uint3 hdr0 = decalBuf.Load3(raw_off(decalBase, entry0));
        uint3 hdr1 = decalBuf.Load3(raw_off(decalBase, entry1));
        bool act0  = (hdr0.x | hdr0.z) != 0u;
        bool act1  = (hdr1.x | hdr1.z) != 0u;

        [branch]
        if (act0)
        {
            uint uvChan0 = (decalBuf.Load(raw_off(decalBase, entry0 + 96u)) >> 16u) & 255u;
            float2 src0  = (uvChan0 != 0u) ? uv1 : uv0;
            decalUV0     = apply_decal_xform(decalBuf, decalBase, entry0, src0);
        }
        [branch]
        if (act1)
        {
            uint uvChan1 = (decalBuf.Load(raw_off(decalBase, entry1 + 96u)) >> 16u) & 255u;
#if PED2_IS_LAYERED
            float2 src1  = (uvChan1 != 0u) ? uv1 : uv0;
#else
            float2 src1  = (uvChan1 == 2u) ? uv2 : ((uvChan1 == 1u) ? uv1 : uv0);
#endif
            decalUV1     = apply_decal_xform(decalBuf, decalBase, entry1, src1);
        }
    }

    // Assemble vertex output (final cast to float16_t ONLY on OSG1 fp16 fields -> 0 f16 ALU).
    VertexOut v;
    v.pos = clipPos;
#if defined(PED2_VARIANT_LAYERED_F32)
    v.tc0  = float4(uv0, layerUV0);
    v.tc1  = float4(worldN, wetOutN);
    v.tc2  = float4(decalUV0, decalUV1);
    v.tc3  = float4(1.0f, col0.y, col0.z, tc3_w);
    v.tc4  = worldPos;
    v.tc7  = sweatA;
    v.tc5  = worldT;
    v.tc8  = sweatB;
    v.tc6  = worldB;
    v.tc14 = velX;
    v.tc11 = layerUV12;
    v.tc12 = localP;
    v.tc15 = velY;
    v.tc13 = tAniso;
    v.tc16 = prevW;
    v.tc17 = layerUV34;
    v.tc18 = float4(uv2, uv3);
    v.tc19 = bAniso;
    v.col0 = layerIdx;
#elif defined(PED2_VARIANT_4EE6) || defined(PED2_VARIANT_41B1)
    v.tc0  = float4(uv0, layerUV0);
    v.tc1  = IO_F16_4(float4(worldN, wetOutN));
    v.tc2  = IO_F16_4(float4(decalUV0, decalUV1));
    v.tc4  = IO_F16_3(worldPos);
    v.tc3  = IO_F16_4(float4(1.0f, col0.y, col0.z, tc3_w));
    v.tc5  = IO_F16_4(float4(worldT, bindBSign));
    v.tc7  = IO_F16_2(float2(sweatA, sweatB));
    v.tc8  = layerUV12;
    v.tc9  = IO_F16_3(localP);
    v.tc11 = IO_F16_3(float3(tDot, bDotRaw, anisoDir.w));
    v.tc13 = float3(velX, velY, prevW);
    v.tc14 = layerUV34;
    v.tc15 = IO_F16_4(float4(uv2, uv3));
    v.col0 = layerIdx;
#elif defined(PED2_VARIANT_005F)
    v.tc0  = float4(uv0, wetOut0, wetOut1);
    v.tc1  = IO_F16_4(float4(worldN, 0.0f));
    v.tc2  = IO_F16_4(float4(decalUV0, decalUV1));
    v.tc4  = IO_F16_3(worldPos);
    v.tc6  = IO_F16_1(1.0f - maskB_z);
    v.tc3  = IO_F16_4(float4(1.0f, col0.y, col0.z, tc3_w));
    v.tc5  = IO_F16_4(float4(worldT, bindBSign));
    v.tc7  = IO_F16_2(float2(sweatA, sweatB));
    v.tc8  = float4(uv2, uv3);
    v.tc9  = IO_F16_3(localP);
    v.tc11 = IO_F16_3(float3(tDot, bDotRaw, anisoDir.w));
    v.tc13 = float3(velX, velY, prevW);
    v.tc15 = IO_F16_4(float4(0.0f, 0.0f, uv3));
#elif defined(PED2_VARIANT_0979)
    v.tc0  = float4(uv0, wetOut0, wetOut1);
    v.tc1  = IO_F16_4(float4(worldN, 0.0f));
    v.tc2  = IO_F16_4(float4(decalUV0, decalUV1));
    v.tc4  = IO_F16_3(worldPos);
    v.tc3  = IO_F16_4(float4(1.0f, col0.y, col0.z, tc3_w));
    v.tc5  = IO_F16_4(float4(worldT, bindBSign));
    v.tc7  = IO_F16_2(float2(sweatA, sweatB));
    v.tc8  = float4(uv2, uv3);
    v.tc9  = IO_F16_3(localP);
    v.tc13 = float3(velX, velY, prevW);
    v.tc15 = IO_F16_4(float4(0.0f, 0.0f, uv3));
#endif
    verts[tid] = v;
}
