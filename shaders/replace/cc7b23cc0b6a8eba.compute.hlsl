// 3D Wind / Velocity Volume Field Injection (Froxel Grid) — Wave 2A replacement for cc7b23cc0b6a8eba
// [numthreads(4, 4, 4)], 3 bindings (cb0, t252, t253), 0 LMul, unified segment frustum evaluator.

#include "view_heap_layout.hlsli"

cbuffer cb0 : register(b0, space0) {
    uint4 ud0;
    uint4 ud1;
};

ByteAddressBuffer t_views  : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint DL_MAX_CB_BASE  = 2147418112u;
static const uint DL_MAX_BIAS_IDX = 2097151u;

static uint load_view(uint base, uint off) {
    return min(t_views.Load(((base + off) >> 5u) << 2u), NULL_SLOT);
}

static ByteAddressBuffer open_raw(uint base, uint off, out uint shift) {
    uint word = t_views.Load(((base + off) >> 5u) << 2u);
    bool in_heap = (word >> 31u) != 0u;
    uint sh = in_heap ? (word << 4u) : t_shifts.Load(min(word, DL_MAX_BIAS_IDX) << 2u);
    shift = min(sh, DL_MAX_CB_BASE);
    return ResourceDescriptorHeap[in_heap ? HEAP_VIEW_SLOT : min(word, NULL_SLOT)];
}

static const float K_EPS_DIST  = asfloat(0x3727c5acu); // 1e-5f
static const float K_EPS_SQ    = asfloat(0x3a83126fu); // 0.001f
static const float K_MIN_SEG2  = asfloat(0x3dcccccdu); // 0.1f
static const float K_QTR_PI    = asfloat(0x3f490fdbu); // pi/4
static const float K_HALF_PI   = asfloat(0x3fc90fdbu); // pi/2
static const float K_PI        = asfloat(0x40490fdbu); // pi

static float mul_zs(float a, float b) {
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

static float3 mul_zs3(float3 a, float b) {
    return float3(mul_zs(a.x, b), mul_zs(a.y, b), mul_zs(a.z, b));
}

// Exact match to console shader's minimax atan2(y, x)
static float atan2_exact(float y, float x) {
    if (x == 0.0f) {
        return (y < 0.0f) ? -K_HALF_PI : K_HALF_PI;
    }
    float r = mul_zs(y, rcp(x));
    float a = abs(r);
    bool gt1 = (a > 1.0f);
    float t = gt1 ? rcp(a) : a;
    float t2 = t * t;
    float p = mad(t2, asfloat(0x3caaae5fu), asfloat(0xbdae5a36u));
    p = mad(p, t2, asfloat(0x3e3876e2u));
    p = mad(p, t2, asfloat(0xbea91d04u));
    p = mad(p, t2, asfloat(0x3f7ff738u));
    float at = gt1 ? mad(-t, p, K_HALF_PI) : (t * p);
    at = (r < 0.0f) ? -at : at;
    if (x < 0.0f) {
        at += (y >= 0.0f) ? K_PI : -K_PI;
    }
    return at;
}

// Active quaternion rotation of v around axis by 2*half_angle:
// q = (axis * sin(half_angle), cos(half_angle))
// out = v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v)
static float3 rot_half_angle(float3 v, float3 axis, float half_angle) {
    float s, c;
    sincos(half_angle, s, c);
    float3 q = axis * s;
    float3 t = cross(q, v) + c * v;
    return mad(2.0f, cross(q, t), v);
}

static float ellipse_radius(float ra, float rb, float angle) {
    if (ra == rb) {
        return ra;
    }
    float s, c;
    sincos(angle, s, c);
    float bc = rb * c;
    float as_ = ra * s;
    float inv_r = rsqrt(mad(as_, as_, bc * bc));
    return mul_zs(ra * rb, inv_r);
}

struct NodeData {
    float3 u;
    float3 n;
    float3 v;
    float3 pos;
    float  ra;
    float  rb;
};

static NodeData load_node(ByteAddressBuffer buf, uint sh, uint vol_base, uint node_idx) {
    uint off = sh + vol_base + (node_idx << 6);
    float4 r0 = asfloat(buf.Load4(off + 92u));
    float4 r1 = asfloat(buf.Load4(off + 108u));
    float4 r2 = asfloat(buf.Load4(off + 124u));
    float2 rd = asfloat(buf.Load2(off + 140u));
    NodeData nd;
    nd.u   = r0.xyz;
    nd.n   = r1.xyz;
    nd.v   = r2.xyz;
    nd.pos = float3(r0.w, r1.w, r2.w);
    nd.ra  = rd.x;
    nd.rb  = rd.y;
    return nd;
}

static float cap_extent_along(NodeData nd, float3 mid, float3 seg_n) {
    float3 d = mid - nd.pos;
    float sgn = (dot(d, seg_n) >= 0.0f) ? 1.0f : -1.0f;
    float3 c_raw = cross(seg_n, nd.n * sgn);
    float c_len2 = dot(c_raw, c_raw);
    float3 c_dir = (c_len2 > K_EPS_SQ) ? (c_raw * rsqrt(c_len2)) : nd.u;
    float ang = -K_HALF_PI - atan2_exact(dot(nd.v, c_dir), dot(nd.u, c_dir));
    float3 r_vec = rot_half_angle(nd.u, nd.n, ang * 0.5f);
    float er = ellipse_radius(nd.ra, nd.rb, ang);
    return dot(mad(er, r_vec, nd.pos - mid), seg_n);
}

static float radial_extent_at(NodeData nd, float3 radial_dir) {
    float ang = -atan2_exact(dot(nd.v, radial_dir), dot(nd.u, radial_dir));
    float3 r_vec = rot_half_angle(nd.u, nd.n, ang * 0.5f);
    float er = ellipse_radius(nd.ra, nd.rb, ang);
    return length(er * r_vec);
}

[numthreads(4, 4, 4)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint t0 = ud1.x;
    uint t1 = ud1.y;
    uint count = ud1.z;
    if (count == 0u) {
        return;
    }

    uint sh1_00;
    ByteAddressBuffer b_grid = open_raw(t1, 0x00u, sh1_00);
    float3 origin = asfloat(b_grid.Load3(sh1_00 + 120u));
    float voxel_size = asfloat(b_grid.Load(sh1_00 + 168u));
    float3 pos = mad(voxel_size, float3(gid) + 0.5f, origin);

    uint vol_sh;
    ByteAddressBuffer b_vols = open_raw(t1, 0x20u, vol_sh);

    uint sh0_00;
    ByteAddressBuffer b_t0 = open_raw(t0, 0x00u, sh0_00);

    float3 acc = float3(0.0f, 0.0f, 0.0f);
    uint hit_count = 0u;
    uint max_vols = min(count, 4096u);

    [loop]
    for (uint i = 0u; i < max_vols; ++i) {
        uint vbase = i * 796u;
        uint boff = vol_sh + vbase;

        float4 m0 = asfloat(b_vols.Load4(boff + 0u));
        float4 m1 = asfloat(b_vols.Load4(boff + 16u));
        float4 m2 = asfloat(b_vols.Load4(boff + 32u));
        float3 aabb_max = asfloat(b_vols.Load3(boff + 60u));
        uint vol_type = b_vols.Load(boff + 76u);

        float3 d_ctr = pos - m2.yzw;
        float3 local_p = mad(d_ctr.z, float3(m1.z, m1.w, m2.x),
                         mad(d_ctr.y, float3(m0.w, m1.x, m1.y),
                             d_ctr.x * m0.xyz));

        if (!all(local_p <= aabb_max)) {
            continue;
        }
        float3 aabb_min = asfloat(b_vols.Load3(boff + 48u));
        if (!all(local_p >= aabb_min)) {
            continue;
        }

        float2 p80_84 = asfloat(b_vols.Load2(boff + 80u));
        float p80 = p80_84.x;
        float p84 = p80_84.y;

        bool hit = false;
        float3 vel = float3(0.0f, 0.0f, 0.0f);

        if (vol_type == 4u) {
            float3 c = float3(
                asfloat(b_vols.Load(boff + 104u)),
                asfloat(b_vols.Load(boff + 120u)),
                asfloat(b_vols.Load(boff + 136u)));
            float3 dv = pos - c;
            bool inside_hemi = true;
            if (p84 >= 0.0f) {
                float3 hdir = asfloat(b_vols.Load3(boff + 108u));
                inside_hemi = (dot(hdir, dv) >= 0.0f);
            }
            if (inside_hemi) {
                float radius = asfloat(b_vols.Load(boff + 140u));
                float strength = asfloat(b_vols.Load(boff + 148u));
                float dist2 = dot(dv, dv);
                float dist = sqrt(dist2);
                float inv_dist = rsqrt(dist2);
                float t = mul_zs(dist, rcp(radius));
                float atten = mad(-saturate(t * t), p80, 1.0f);
                float mag = mul_zs(strength, atten);
                float3 dir_n = (dist > K_EPS_DIST) ? mul_zs3(dv, inv_dist) : float3(0.0f, 0.0f, 0.0f);
                vel = mul_zs3(mul_zs3(dir_n, mag), abs(p84));
                hit = true;
            }
        } else {
            int sub_count = asint(b_vols.Load(boff + 88u));
            bool is_t2 = (vol_type == 2u);
            int seg_k = is_t2 ? 0 : (sub_count - 1);

            [loop]
            for (; seg_k >= 0; --seg_k) {
                uint i0 = is_t2 ? 0u : (uint)seg_k;
                uint i1 = is_t2 ? (uint)sub_count : (uint)(seg_k + 1);

                NodeData n0 = load_node(b_vols, vol_sh, vbase, i0);
                NodeData n1 = load_node(b_vols, vol_sh, vbase, i1);

                float3 seg = n1.pos - n0.pos;
                float seg_len2 = dot(seg, seg);
                if (seg_len2 >= K_MIN_SEG2) {
                    float inv_seg_len = rsqrt(seg_len2);
                    float3 seg_n = seg * inv_seg_len;
                    float3 mid = 0.5f * (n0.pos + n1.pos);

                    float proj0 = cap_extent_along(n0, mid, seg_n);
                    float proj1 = cap_extent_along(n1, mid, seg_n);

                    float ext_diff = proj0 - proj1;
                    float ext_sum  = proj0 + proj1;
                    float slab_len = length(ext_diff * seg_n);
                    float slab_half = 0.5f * slab_len;
                    float3 slab_center = 0.5f * mad(ext_sum, seg_n, n0.pos + n1.pos);
                    float slab_dist = dot(pos, seg_n) - dot(slab_center, seg_n);

                    if (abs(slab_dist) <= slab_half) {
                        float xy_len2 = mad(seg_n.x, seg_n.x, seg_n.y * seg_n.y);
                        float inv_xy = rsqrt(xy_len2);
                        bool has_xy = (xy_len2 > K_EPS_SQ);
                        float3 b1 = float3(
                            has_xy ? (seg_n.y * inv_xy) : 1.0f,
                            has_xy ? (-seg_n.x * inv_xy) : 0.0f,
                            0.0f);
                        float3 b2 = cross(b1, seg_n);

                        float3 perp = mad(-slab_dist, seg_n, pos - slab_center);
                        float perp_len2 = dot(perp, perp);
                        float3 radial_dir = (perp_len2 > K_EPS_SQ) ? (perp * rsqrt(perp_len2)) : b1;

                        float rc1 = dot(b1.xy, pos.xy) - dot(b1.xy, slab_center.xy);
                        float rc2 = dot(b2, pos) - dot(b2, slab_center);
                        float radial_dist = sqrt(mad(rc2, rc2, rc1 * rc1));

                        float rad0 = radial_extent_at(n0, radial_dir);
                        float rad1 = radial_extent_at(n1, radial_dir);
                        float slab_t = (slab_len > 0.0f) ? mul_zs(slab_dist + slab_half, rcp(slab_len)) : 0.0f;
                        float max_rad = mad(slab_t, rad1 - rad0, rad0);

                        if (radial_dist <= max_rad) {
                            float3 d_p0 = pos - n0.pos;
                            float c0_proj = dot(slab_center - n0.pos, seg_n);
                            float p0_proj = dot(d_p0, seg_n);
                            bool pass_c0 = true;
                            if (abs(p0_proj) < slab_half - abs(c0_proj)) {
                                float sgn0 = (c0_proj >= 0.0f) ? 1.0f : -1.0f;
                                pass_c0 = (dot(d_p0, n0.n * sgn0) >= 0.0f);
                            }

                            if (pass_c0) {
                                float3 d_p1 = pos - n1.pos;
                                float c1_proj = dot(slab_center - n1.pos, seg_n);
                                float p1_proj = dot(d_p1, seg_n);
                                bool pass_c1 = true;
                                if (abs(p1_proj) < slab_half - abs(c1_proj)) {
                                    float sgn1 = (c1_proj >= 0.0f) ? 1.0f : -1.0f;
                                    pass_c1 = (dot(d_p1, n1.n * sgn1) >= 0.0f);
                                }

                                if (pass_c1) {
                                    float seg_len = sqrt(seg_len2);
                                    float axial_t = saturate((seg_len > 0.0f) ? (abs(p0_proj) * inv_seg_len) : 0.0f);
                                    float radial_t = (max_rad > 0.0f) ? saturate(mul_zs(radial_dist, rcp(max_rad))) : 1.0f;

                                    uint off0 = boff + (i0 << 6);
                                    uint off1 = boff + (i1 << 6);
                                    float2 sp0 = asfloat(b_vols.Load2(off0 + 148u));
                                    float2 sp1 = asfloat(b_vols.Load2(off1 + 148u));
                                    float speed = mad(sp1.x - sp0.x, axial_t, sp0.x);

                                    float3 swirl_axis = cross(radial_dir, seg_n);
                                    float3 out_dir = float3(0.0f, 0.0f, 0.0f);
                                    float falloff = 1.0f - radial_t;

                                    if (vol_type == 0u) {
                                        out_dir = p84 * swirl_axis;
                                        falloff = mad(-(radial_t * radial_t), radial_t, 1.0f);
                                    } else if (vol_type == 1u) {
                                        float3 n_interp = mad(n1.n - n0.n, axial_t, n0.n);
                                        out_dir = rot_half_angle(n_interp, swirl_axis, K_QTR_PI * radial_t);
                                        falloff = 1.0f - radial_t;
                                    } else if (is_t2 || vol_type == 3u || vol_type == 5u) {
                                        float swirl = mad(sp1.y - sp0.y, axial_t, sp0.y);
                                        float half_ang = (K_QTR_PI * p84) * radial_t * swirl;
                                        float3 n_interp = mad(n1.n - n0.n, axial_t, n0.n);
                                        out_dir = rot_half_angle(n_interp, swirl_axis, half_ang);
                                        falloff = mad(-radial_t, p80, 1.0f);
                                    }

                                    vel = out_dir * (speed * falloff);
                                    hit = true;
                                    break;
                                }
                            }
                        }
                    }
                }

                if (is_t2) {
                    break;
                }
            }
        }

        if (hit) {
            hit_count += 1u;
            if (vol_type == 2u) {
                float dt_scale = asfloat(b_t0.Load(sh0_00 + 144u));
                vel = mul_zs3(vel, dt_scale);
            }
            acc += vel;
        }
    }

    if (hit_count != 0u) {
        float max_speed = asfloat(b_grid.Load(sh1_00 + 196u));
        float inv_cnt = rcp((float)hit_count);
        RWTexture3D<float4> uav = ResourceDescriptorHeap[load_view(t1, 0x40u)];
        float3 cur = uav[gid].xyz;
        float3 nxt = mad(acc, inv_cnt, cur);
        float3 clamped = clamp(nxt, -max_speed, max_speed);
        uav[gid] = float4(clamped, 1.0f);
    }
}
