#include <metal_stdlib>
using namespace metal;

struct Camera {
    float4 right, up, back, center; // w: water scale, relative waterline, distance, radius
    float4 viewport;
    float4 sun; // world direction, lighting strength
    float4 surface; // surface ID, shadow pass, reserved, reserved
    float4 spaceLight; // enabled, sun intensity, ambient fill, reserved
};

// The star, planetary terminator and foreground use the same world-space key.
static float3 solarKey() { return normalize(float3(-1,-.35,.24)); }

enum SurfaceID { SkyOnly, Water, Ground, Sand, Grass };

static float3 keyDirection(float3 sun) {
    float night = 1 - smoothstep(-.24f, 0.f, sun.z);
    // Keep sunset shadows finite and transition to the fixed moon direction.
    return normalize(mix(float3(sun.xy, max(.26f, sun.z)), float3(-1,-.33,.19), night));
}

struct Projected {
    float2 center;       // offset  0,  8 B (align 8)
    half4 colorOpacity;  // offset  8,  8 B (align 8): xyz = rgb, w = opacity
    float depth;         // offset 16,  4 B (align 4)
    half2 axisX;         // offset 20,  4 B (align 4)
    half axisY;          // offset 24,  2 B (align 2): y component only (x is always 0)
    ushort _pad0;        // offset 26,  2 B
    uint _pad1;          // offset 28,  4 B -> sizeof(Projected) == 32
};
static_assert(sizeof(Projected) == 32, "Projected must be 32 bytes");

// One splat range's similarity transform: world = scale * R(local) + translation.
// rotation is a unit quaternion in wxyz order.
struct GaussianTransform {
    float4 translationScale; // xyz: translation, w: uniform scale
    float4 rotation; // wxyz
    float4 lod; // x: projected-axis threshold in pixels (0 disables), y: opacity floor
};

static float3 rotateByQuaternion(float3 v, float4 q) {
    return v + 2 * cross(q.yzw, cross(q.yzw, v) + q.x * v);
}

static float4 composeQuaternion(float4 a, float4 b) {
    return float4(a.x * b.x - dot(a.yzw, b.yzw),
                  a.x * b.yzw + b.x * a.yzw + cross(a.yzw, b.yzw));
}

static_assert(sizeof(packed_half3) == 6, "packed_half3 must be 6 bytes");

// Real spherical harmonics in the coefficient order used by 3D Gaussian PLY.
static float3 shade(device const packed_half3 *c, uint count, float3 direction) {
    float x = direction.x, y = direction.y, z = direction.z;
    float3 rgb = 0.5f + 0.28209479f * float3(c[0]);
    if (count >= 4) {
        rgb += 0.48860251f * (-y * float3(c[1]) + z * float3(c[2]) - x * float3(c[3]));
    }
    if (count >= 9) {
        rgb += 1.09254843f * (x*y*float3(c[4]) - y*z*float3(c[5]) - x*z*float3(c[7]))
             + 0.31539156f * (3*z*z-1)*float3(c[6]) + 0.54627422f * (x*x-y*y)*float3(c[8]);
    }
    if (count >= 16) {
        rgb += -0.59004359f * y*(3*x*x-y*y)*float3(c[9])
             + 2.89061144f * x*y*z*float3(c[10])
             - 0.45704580f * y*(5*z*z-1)*float3(c[11])
             + 0.37317633f * z*(5*z*z-3)*float3(c[12])
             - 0.45704580f * x*(5*z*z-1)*float3(c[13])
             + 1.44530572f * z*(x*x-y*y)*float3(c[14])
             - 0.59004359f * x*(x*x-3*y*y)*float3(c[15]);
    }
    return saturate(rgb);
}

// Ground only needs coverage and depth. Specialize the shared projection
// so the compact pass never touches the color or depth-ordering buffers.
constant bool compactShadow [[function_constant(0)]];
struct ShadowPoint {
    float2 center;       // offset  0,  8 B (align 8)
    half4 axesOpacity;   // offset  8,  8 B (align 8): xy = axisX, z = axisY, w = opacity
    float depth;         // offset 16,  4 B (align 4)
    uint _pad;           // offset 20,  4 B -> sizeof(ShadowPoint) == 24
};
static_assert(sizeof(ShadowPoint) == 24, "ShadowPoint must be 24 bytes");

// Fixed-point optical depth threshold 5.0 (1 - exp(-5) = 0.9933 -> max ground error < 1/255).
constant uint SHADOW_SAT = 1280u;
// Fixed-point optical depth threshold 6.0 (exp(-6.0) = 0.00248 < 0.64/255).
constant uint OCC_SAT = 1536u;
constant uint OCC_CULLED = 0xFFFFFFFFu;

kernel void projectGaussians(device const packed_float3 *positions [[buffer(0)]],
                             device const packed_float3 *scales [[buffer(1)]],
                             device const float4 *rotations [[buffer(2)]],
                             device const float *opacity [[buffer(3)]],
                             device const packed_half3 *sh [[buffer(4)]],
                             device void *output [[buffer(5)]],
                             device atomic_uint *bins [[buffer(6)]],
                             constant Camera &cam [[buffer(7)]],
                             constant GaussianTransform &transform [[buffer(8)]],
                             constant uint &baseOffset [[buffer(9)]],
                             device void *aux [[buffer(10)]],
                             uint localIndex [[thread_position_in_grid]]) {
    uint i = baseOffset + localIndex;
    device uint *sortKeys = static_cast<device uint *>(aux);
    if (!compactShadow) sortKeys[i] = 0u;
    float alphaIn = opacity[i];
    if (!(alphaIn > 1.f/255)) return;
    float4 entityRotation = transform.rotation;
    float3 p = transform.translationScale.w
                   * rotateByQuaternion(float3(positions[i]), entityRotation)
               + transform.translationScale.xyz - cam.center.xyz;
    bool shadow = compactShadow || cam.surface.y > 0;
    float3 key = cam.spaceLight.x > 0 ? solarKey() : keyDirection(cam.sun.xyz);
    float2 shear = key.xy / key.z;
    float height = p.z - cam.up.w;
    float shadowAlpha = 0.f;
    if (shadow) {
        shadowAlpha = alphaIn * (.7f * exp(-.6f * max(0.f, height) / cam.center.w));
        if (compactShadow && shadowAlpha <= 1.f / 255.f) return;
        p.xy -= height * shear;
        p.z = cam.up.w;
    }
    float z = dot(p, cam.back.xyz);
    float depth = cam.back.w - z;
    if (!(depth > 0.001f * cam.center.w)) return;

    float2 plane = float2(dot(p, cam.right.xyz), dot(p, cam.up.xyz)) / depth;
    float2 pixel = plane * cam.viewport.z;
    float3 a = cam.right.xyz + plane.x * cam.back.xyz;
    float3 b = cam.up.xyz + plane.y * cam.back.xyz;
    if (shadow) {
        // Apply the ground projection to the covariance as well as the center.
        a.z = -dot(a.xy, shear);
        b.z = -dot(b.xy, shear);
    }
    float3 rawScale = float3(scales[i]) * transform.translationScale.w * (cam.viewport.z / depth);
    uint W = uint(cam.viewport.x);
    uint H = uint(cam.viewport.y);
    int2 ip = int2(floor(pixel + 0.5f * cam.viewport.xy));
    bool insideGrid = ip.x >= 0 && ip.x < int(W) && ip.y >= 0 && ip.y < int(H);
    bool interior = ip.x > 0 && ip.x + 1 < int(W) && ip.y > 0 && ip.y + 1 < int(H);
    uint pixIdx = insideGrid ? (uint(ip.y) * W + uint(ip.x)) : 0u;
    device atomic_uint *shadowOcc = static_cast<device atomic_uint *>(aux);
    // Early read-only saturation check before loading rotations or computing Jacobian.
    if (compactShadow && interior) {
        float maxScale = max(rawScale.x, max(rawScale.y, rawScale.z));
        float maxRadius = maxScale * max(length(a), length(b));
        if (maxRadius <= 1.2f
            && atomic_load_explicit(shadowOcc + pixIdx, memory_order_relaxed) >= SHADOW_SAT
            && atomic_load_explicit(shadowOcc + pixIdx - 1, memory_order_relaxed) >= SHADOW_SAT
            && atomic_load_explicit(shadowOcc + pixIdx + 1, memory_order_relaxed) >= SHADOW_SAT
            && atomic_load_explicit(shadowOcc + pixIdx - W, memory_order_relaxed) >= SHADOW_SAT
            && atomic_load_explicit(shadowOcc + pixIdx + W, memory_order_relaxed) >= SHADOW_SAT) {
            return;
        }
    }

    // Transform the two perspective Jacobian rows into local ellipsoid space.
    // Inputs use unit quaternions in wxyz order. Use the inverse rotation.
    float4 q = composeQuaternion(entityRotation, rotations[i]);
    float3 v = -q.yzw;
    float3 s = rawScale;
    a = s * (a + 2 * cross(v, cross(v, a) + q.x*a));
    b = s * (b + 2 * cross(v, cross(v, b) + q.x*b));
    float xx = dot(a,a) + 0.3f, yy = dot(b,b) + 0.3f, xy = dot(a,b);
    if (any(abs(pixel) > 0.5f * cam.viewport.xy + 3 * sqrt(float2(xx, yy)))) return;
    // Animated-mode distance LOD (coverage-preserving): applied only to the
    // quarter-resolution secondary pass (slot 1). Foreground (slot 0) passes
    // lod.x == 0 so dense sub-pixel armor surfaces keep 100% coverage.
    // `sortKeys[i]` is still 0 here and no bin is counted, so the histogram,
    // scan, and ordering kernels stay in sync on culled splats.
    if (transform.lod.x > 0.f && sqrt(max(xx, yy)) < transform.lod.x
        && alphaIn < transform.lod.y) return;

    // Cholesky factor of projected covariance maps a unit disc onto the ellipse.
    float l = sqrt(xx), m = xy / l;
    float2 ndc = 2.f / cam.viewport.xy;
    float2 axisX = ndc * float2(l, m);
    float axisY = ndc.y * sqrt(max(0.f, yy - m*m));
    if (compactShadow) {
        if (shadowAlpha <= 0.f) return;
        float extent = min(3.f, sqrt(max(0.f, 2.f * log(shadowAlpha * 255.f))));
        float hx = extent * abs(l);
        float hy = extent * (abs(m) + sqrt(max(0.f, yy - m * m)));
        float2 cPx = pixel + 0.5f * cam.viewport.xy;
        int x0 = max(0, int(floor(cPx.x - hx)));
        int x1 = min(int(W) - 1, int(ceil(cPx.x + hx)));
        int y0 = max(0, int(floor(cPx.y - hy)));
        int y1 = min(int(H) - 1, int(ceil(cPx.y + hy)));
        if (x0 > x1 || y0 > y1) return;
        if ((x1 - x0) <= 6 && (y1 - y0) <= 6) {
            bool covered = true;
            for (int py = y0; py <= y1 && covered; py++) {
                uint row = uint(py) * W;
                for (int px = x0; px <= x1; px++) {
                    if (atomic_load_explicit(shadowOcc + row + uint(px), memory_order_relaxed) < SHADOW_SAT) {
                        covered = false;
                        break;
                    }
                }
            }
            if (covered) return;
        }
        float eff = min(0.99f, shadowAlpha * 0.65f);
        uint tau = uint(clamp(-log(max(1.f - eff, 1e-3f)) * 256.f, 1.f, 1024.f));
        if (insideGrid && atomic_load_explicit(shadowOcc + pixIdx, memory_order_relaxed) < SHADOW_SAT) {
            atomic_fetch_add_explicit(shadowOcc + pixIdx, tau, memory_order_relaxed);
        }
        if (hx >= 1.0f || hy >= 1.0f) {
            const int2 offsets[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
            for (uint n = 0u; n < 4u; n++) {
                int nx = ip.x + offsets[n].x;
                int ny = ip.y + offsets[n].y;
                if (nx >= 0 && nx < int(W) && ny >= 0 && ny < int(H)) {
                    uint nIdx = uint(ny) * W + uint(nx);
                    if (atomic_load_explicit(shadowOcc + nIdx, memory_order_relaxed) < SHADOW_SAT) {
                        atomic_fetch_add_explicit(shadowOcc + nIdx, tau, memory_order_relaxed);
                    }
                }
            }
        }
        // One reservation per active SIMD group. Buffer 6 is the indirect
        // draw in this specialization, with instanceCount in word 1.
        uint offset = simd_prefix_exclusive_sum(1u);
        uint size = simd_sum(1u);
        uint base = 0;
        if (simd_is_first()) {
            base = atomic_fetch_add_explicit(bins + 1, size, memory_order_relaxed);
        }
        device ShadowPoint *points = static_cast<device ShadowPoint *>(output);
        points[simd_broadcast_first(base) + offset] = {
            ndc * pixel, half4(half(axisX.x), half(axisX.y), half(axisY), half(shadowAlpha)),
            .001f * cam.center.w / depth, 0u
        };
        return;
    }
    uint count = uint(cam.viewport.w);
    float3 color = 0.f;
    float outOpacity = alphaIn;
    if (shadow) {
        outOpacity = shadowAlpha;
        if (outOpacity <= 0.f) return;
    } else {
        float3 view = normalize(cam.back.w*cam.back.xyz - p);
        // SH coefficients stay in splat-local space: evaluate with the view
        // direction rotated by the inverse entity rotation.
        float4 inverseRotation = float4(entityRotation.x, -entityRotation.yzw);
        color = shade(sh + i*count, count, rotateByQuaternion(-view, inverseRotation));
        if (cam.sun.w > 0 || cam.spaceLight.x > 0) {
            // The shortest axis approximates a surface normal for flat Gaussians.
            // Orient it toward the viewer and reject ambiguous rod/sphere axes.
            float3 axis = s.x <= min(s.y,s.z) ? float3(1,0,0) :
                          s.y <= s.z ? float3(0,1,0) : float3(0,0,1);
            float3 n = axis + 2 * cross(q.yzw, cross(q.yzw, axis) + q.x*axis);
            float shortest = dot(axis,s);
            float middle = max(1e-6f, s.x+s.y+s.z-shortest-max(s.x,max(s.y,s.z)));
            float confidence = smoothstep(.05f,.6f,1-shortest/middle);
            n = dot(n,view) < 0 ? -n : n;
            float diffuse = saturate(dot(n,key));
            float3 direct = mix(float3(1,.65,.4),float3(1,.98,.95),smoothstep(0.f,.4f,cam.sun.z));
            direct = mix(float3(.5,.68,1),direct,smoothstep(-.24f,0.f,cam.sun.z));
            float3 irradiance = float3(.69,.72,.79) + .76f * diffuse * direct;
            if (cam.spaceLight.x > 0) {
                float fill = cam.spaceLight.z;
                float keyLight = mix(.32f, diffuse, confidence);
                float rim = pow(saturate(1-dot(n,view)), 3.f) * confidence;
                color *= fill * float3(.82,.9,1.2) + cam.spaceLight.y * keyLight * float3(1,.91,.77);
                color += rim * cam.spaceLight.y * float3(.14,.22,.34);
            } else {
                color *= mix(float3(1),irradiance,confidence * cam.sun.w);
            }
        }
        color = saturate(color);
    }
    if (cam.right.w > 0) {
        float haze = .25f * smoothstep(-.38f,.85f,-z / cam.center.w);
        color = mix(color, float3(.64,.59,.72), haze);
        // Feather the waterline in world space, independent of orbit and zoom.
        float elevation = (p.z - cam.up.w) / cam.right.w;
        outOpacity *= smoothstep(-.012f, .029f, elevation);
        if (outOpacity == 0.f) return; // Keep bin counts in sync with orderGaussians.
        color = mix(float3(.045,.2,.28), color, smoothstep(-.008f,.05f,elevation));
    }
    device Projected *out = static_cast<device Projected *>(output);
    // Same near plane and reversed perspective depth as triangle vertices.
    out[i] = {
        ndc * pixel,
        half4(half3(color), half(outOpacity)),
        .001f * cam.center.w / depth,
        half2(axisX),
        half(axisY),
        0u,
        0u
    };
    // Map any positive depth monotonically onto [0, 65535] without clamping
    // animated splats that move outside ±framingRadius.
    uint bin = uint(saturate(cam.back.w / (cam.back.w + depth)) * 65535.f);
    sortKeys[i] = bin + 1u;
    // Coalesce matching depth bins across active SIMD lanes to cut global atomics.
    bool done = false;
    while (!done) {
        uint leader = simd_broadcast_first(bin);
        if (bin == leader) {
            uint countInBin = simd_sum(1u);
            if (simd_is_first()) {
                atomic_fetch_add_explicit(bins + leader, countInBin, memory_order_relaxed);
            }
            done = true;
        }
    }
}

// One 256-thread group scans 256 bins per lane. Store the visible instance
// count directly in the indirect draw arguments, avoiding a CPU readback.
kernel void scanGaussians(device uint *bins [[buffer(0)]], device uint *args [[buffer(1)]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint sums[256];
    uint base = lane * 256, sum = 0;
    for (uint j = 0; j < 256; j++) sum += bins[base+j];
    sums[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = 0;
    for (uint j = 0; j < lane; j++) offset += sums[j];
    for (uint j = 0; j < 256; j++) {
        uint n = bins[base+j];
        bins[base+j] = offset;
        offset += n;
    }
    if (lane == 255) {
        args[0] = 4; args[1] = offset; args[2] = 0; args[3] = 0;
    }
}

kernel void orderGaussians(device const uint *sortKeys [[buffer(0)]],
                           device atomic_uint *bins [[buffer(1)]],
                           device uint *order [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    uint key = sortKeys[i];
    if (key == 0u) return;
    uint bin = key - 1u;
    bool done = false;
    while (!done) {
        uint leader = simd_broadcast_first(bin);
        if (bin == leader) {
            uint offset = simd_prefix_exclusive_sum(1u);
            uint size = simd_sum(1u);
            uint base = 0u;
            if (simd_is_first()) {
                base = atomic_fetch_add_explicit(bins + leader, size, memory_order_relaxed);
            }
            order[simd_broadcast_first(base) + offset] = i;
            done = true;
        }
    }
}

// Front-to-back exact-order screen-space occlusion compaction for animated
// foreground passes (slot 0). Splits sorted indices into 8 slices from
// closest to farthest, tests each slice strictly read-only against the 2x2
// saturated-tile pyramid built from strictly closer slices, then compacts
// survivors in original order.
kernel void prepareOcclusion(device const uint *args [[buffer(0)]],
                             device uint *occMeta [[buffer(1)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    uint visible = args[1];
    for (uint s = 0u; s < 8u; s++) {
        uint lo = ((7u - s) * visible) / 8u;
        uint hi = ((8u - s) * visible) / 8u;
        uint len = hi - lo;
        uint tgs = (len + 255u) / 256u;
        uint active = len > 0u ? 1u : 0u;
        occMeta[s * 4u + 0u] = tgs;
        occMeta[s * 4u + 1u] = active;
        occMeta[s * 4u + 2u] = active;
        occMeta[s * 4u + 3u] = 0u;
        occMeta[32u + s * 2u + 0u] = lo;
        occMeta[32u + s * 2u + 1u] = len;
    }
    uint numBlocks = (visible + 1023u) / 1024u;
    uint activeBlocks = numBlocks > 0u ? 1u : 0u;
    occMeta[96u] = numBlocks;
    occMeta[97u] = activeBlocks;
    occMeta[98u] = activeBlocks;
    occMeta[99u] = 0u;
    occMeta[100u] = visible;
    occMeta[101u] = numBlocks;
}

static void accumulateOccPixel(device atomic_uint *occCoverage, uint W, uint H,
                               int px, int py, float2 cPx, float2 axPx, float ayPx,
                               float opacity) {
    if (px < 0 || px >= int(W) || py < 0 || py >= int(H)) return;
    uint pIdx = uint(py) * W + uint(px);
    if (atomic_load_explicit(occCoverage + pIdx, memory_order_relaxed) >= OCC_SAT) return;
    if (abs(axPx.x) <= 1e-5f || ayPx <= 1e-5f) return;
    float2 d = float2(float(px) + 0.5f, float(py) + 0.5f) - cPx;
    float u = d.x / axPx.x;
    float v = (d.y - u * axPx.y) / ayPx;
    float r2 = u * u + v * v;
    if (r2 > 9.f) return;
    float eff = min(0.99f, opacity * exp(-0.5f * r2) * 0.90f);
    if (eff <= 1.f / 255.f) return;
    uint tau = uint(clamp(-log(max(1.f - eff, 1e-3f)) * 256.f, 0.f, 1024.f));
    if (tau > 0u) {
        atomic_fetch_add_explicit(occCoverage + pIdx, tau, memory_order_relaxed);
    }
}

kernel void buildTileRaw(device const uint *occCoverage [[buffer(0)]],
                         device uchar *tileRaw [[buffer(1)]],
                         constant Camera &cam [[buffer(2)]],
                         uint2 tid [[thread_position_in_grid]]) {
    uint W = uint(cam.viewport.x);
    uint H = uint(cam.viewport.y);
    uint tW = (W + 1u) >> 1u;
    uint tH = (H + 1u) >> 1u;
    if (tid.x >= tW || tid.y >= tH) return;
    uint x0 = tid.x << 1u;
    uint y0 = tid.y << 1u;
    uint x1 = min(x0 + 1u, W - 1u);
    uint y1 = min(y0 + 1u, H - 1u);
    bool sat = occCoverage[y0 * W + x0] >= OCC_SAT
            && occCoverage[y0 * W + x1] >= OCC_SAT
            && occCoverage[y1 * W + x0] >= OCC_SAT
            && occCoverage[y1 * W + x1] >= OCC_SAT;
    tileRaw[tid.y * tW + tid.x] = sat ? 1u : 0u;
}

kernel void buildTileSafe(device const uchar *tileRaw [[buffer(0)]],
                          device uchar *tileSafe [[buffer(1)]],
                          constant Camera &cam [[buffer(2)]],
                          uint2 tid [[thread_position_in_grid]]) {
    uint W = uint(cam.viewport.x);
    uint H = uint(cam.viewport.y);
    uint tW = (W + 1u) >> 1u;
    uint tH = (H + 1u) >> 1u;
    if (tid.x >= tW || tid.y >= tH) return;
    uchar mask = 0u;
    if (tid.x >= 1u && tid.x + 1u < tW && tid.y >= 1u && tid.y + 1u < tH) {
        bool ok3 = true;
        for (int dy = -1; dy <= 1 && ok3; dy++) {
            uint row = uint(int(tid.y) + dy) * tW;
            for (int dx = -1; dx <= 1; dx++) {
                if (tileRaw[row + uint(int(tid.x) + dx)] == 0u) {
                    ok3 = false;
                    break;
                }
            }
        }
        if (ok3) mask |= 1u;
    }
    if ((mask & 1u) != 0u && tid.x >= 2u && tid.x + 2u < tW && tid.y >= 2u && tid.y + 2u < tH) {
        bool ok5 = true;
        for (int dy = -2; dy <= 2 && ok5; dy++) {
            uint row = uint(int(tid.y) + dy) * tW;
            for (int dx = -2; dx <= 2; dx++) {
                if (tileRaw[row + uint(int(tid.x) + dx)] == 0u) {
                    ok5 = false;
                    break;
                }
            }
        }
        if (ok5) mask |= 2u;
    }
    tileSafe[tid.y * tW + tid.x] = mask;
}

kernel void cullOccSlice(device const Projected *points [[buffer(0)]],
                         device uint *order [[buffer(1)]],
                         device const uchar *tileSafe [[buffer(2)]],
                         constant Camera &cam [[buffer(3)]],
                         device const uint *occMeta [[buffer(4)]],
                         constant uint &sliceIndex [[buffer(5)]],
                         uint tid [[thread_position_in_grid]]) {
    uint lo = occMeta[32u + sliceIndex * 2u];
    uint len = occMeta[32u + sliceIndex * 2u + 1u];
    if (tid >= len) return;
    uint k = lo + tid;
    uint idx = order[k];
    Projected g = points[idx];
    float opacity = float(g.colorOpacity.w);
    if (opacity <= 1.f / 255.f) {
        order[k] = OCC_CULLED;
        return;
    }
    uint W = uint(cam.viewport.x);
    uint H = uint(cam.viewport.y);
    float extent = min(3.f, sqrt(max(0.f, 2.f * log(opacity * 255.f))));
    float2 halfVP = 0.5f * cam.viewport.xy;
    float2 cPx = g.center * halfVP + halfVP;
    float2 axPx = float2(g.axisX) * halfVP;
    float ayPx = float(g.axisY) * halfVP.y;
    float hx = extent * abs(axPx.x);
    float hy = extent * (abs(axPx.y) + abs(ayPx));
    int x0 = max(0, int(floor(cPx.x - hx)));
    int x1 = min(int(W) - 1, int(ceil(cPx.x + hx)));
    int y0 = max(0, int(floor(cPx.y - hy)));
    int y1 = min(int(H) - 1, int(ceil(cPx.y + hy)));
    if (x0 > x1 || y0 > y1) {
        order[k] = OCC_CULLED;
        return;
    }
    int ix = int(floor(cPx.x));
    int iy = int(floor(cPx.y));
    if (ix >= 0 && ix < int(W) && iy >= 0 && iy < int(H)) {
        uint tW = (W + 1u) >> 1u;
        uchar mask = tileSafe[(uint(iy) >> 1u) * tW + (uint(ix) >> 1u)];
        if ((hx <= 2.0f && hy <= 2.0f && (mask & 1u) != 0u)
            || (hx <= 4.0f && hy <= 4.0f && (mask & 2u) != 0u)) {
            order[k] = OCC_CULLED;
            return;
        }
    }
}

kernel void accumOccSlice(device const Projected *points [[buffer(0)]],
                          device const uint *order [[buffer(1)]],
                          device atomic_uint *occCoverage [[buffer(2)]],
                          constant Camera &cam [[buffer(3)]],
                          device const uint *occMeta [[buffer(4)]],
                          constant uint &sliceIndex [[buffer(5)]],
                          uint tid [[thread_position_in_grid]]) {
    uint lo = occMeta[32u + sliceIndex * 2u];
    uint len = occMeta[32u + sliceIndex * 2u + 1u];
    if (tid >= len) return;
    uint idx = order[lo + tid];
    if (idx == OCC_CULLED) return;
    Projected g = points[idx];
    float opacity = float(g.colorOpacity.w);
    if (opacity < 0.05f) return;
    uint W = uint(cam.viewport.x);
    uint H = uint(cam.viewport.y);
    float extent = min(3.f, sqrt(max(0.f, 2.f * log(opacity * 255.f))));
    float2 halfVP = 0.5f * cam.viewport.xy;
    float2 cPx = g.center * halfVP + halfVP;
    float2 axPx = float2(g.axisX) * halfVP;
    float ayPx = float(g.axisY) * halfVP.y;
    float hx = extent * abs(axPx.x);
    float hy = extent * (abs(axPx.y) + abs(ayPx));
    int ix = int(floor(cPx.x));
    int iy = int(floor(cPx.y));
    accumulateOccPixel(occCoverage, W, H, ix, iy, cPx, axPx, ayPx, opacity);
    if (opacity >= 0.25f && (hx >= 0.9f || hy >= 0.9f)) {
        accumulateOccPixel(occCoverage, W, H, ix - 1, iy, cPx, axPx, ayPx, opacity);
        accumulateOccPixel(occCoverage, W, H, ix + 1, iy, cPx, axPx, ayPx, opacity);
        accumulateOccPixel(occCoverage, W, H, ix, iy - 1, cPx, axPx, ayPx, opacity);
        accumulateOccPixel(occCoverage, W, H, ix, iy + 1, cPx, axPx, ayPx, opacity);
    }
    if (opacity >= 0.45f && hx >= 1.5f && hy >= 1.5f) {
        accumulateOccPixel(occCoverage, W, H, ix - 1, iy - 1, cPx, axPx, ayPx, opacity);
        accumulateOccPixel(occCoverage, W, H, ix + 1, iy - 1, cPx, axPx, ayPx, opacity);
        accumulateOccPixel(occCoverage, W, H, ix - 1, iy + 1, cPx, axPx, ayPx, opacity);
        accumulateOccPixel(occCoverage, W, H, ix + 1, iy + 1, cPx, axPx, ayPx, opacity);
    }
}

kernel void countAliveBlocks(device const uint *order [[buffer(0)]],
                             device uint *blockCounts [[buffer(1)]],
                             device const uint *occMeta [[buffer(2)]],
                             uint tgId [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    uint visible = occMeta[100u];
    uint baseIdx = tgId * 1024u + tid * 4u;
    uint local = 0u;
    for (uint j = 0u; j < 4u; j++) {
        uint idx = baseIdx + j;
        if (idx < visible && order[idx] != OCC_CULLED) local++;
    }
    threadgroup uint tgBuf[256];
    tgBuf[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) tgBuf[tid] += tgBuf[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) blockCounts[tgId] = tgBuf[0];
}

kernel void scanAliveBlocks(device uint *blockCounts [[buffer(0)]],
                            device uint *args [[buffer(1)]],
                            device const uint *occMeta [[buffer(2)]],
                            uint lane [[thread_index_in_threadgroup]]) {
    uint numBlocks = occMeta[101u];
    threadgroup uint sums[256];
    uint base = lane * 256u, sum = 0u;
    for (uint j = 0u; j < 256u; j++) {
        uint idx = base + j;
        if (idx < numBlocks) sum += blockCounts[idx];
    }
    sums[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = 0u;
    for (uint j = 0u; j < lane; j++) offset += sums[j];
    for (uint j = 0u; j < 256u; j++) {
        uint idx = base + j;
        if (idx < numBlocks) {
            uint n = blockCounts[idx];
            blockCounts[idx] = offset;
            offset += n;
        }
    }
    if (lane == 255u) {
        args[0] = 4u; args[1] = offset; args[2] = 0u; args[3] = 0u;
    }
}

kernel void compactAlive(device const uint *order [[buffer(0)]],
                         device const uint *blockOffsets [[buffer(1)]],
                         device uint *compactOrder [[buffer(2)]],
                         device const uint *occMeta [[buffer(3)]],
                         uint tgId [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    uint visible = occMeta[100u];
    uint baseIdx = tgId * 1024u + tid * 4u;
    uint vals[4];
    bool keep[4];
    uint myCount = 0u;
    for (uint j = 0u; j < 4u; j++) {
        uint idx = baseIdx + j;
        if (idx < visible) {
            uint v = order[idx];
            vals[j] = v;
            keep[j] = (v != OCC_CULLED);
            if (keep[j]) myCount++;
        } else {
            vals[j] = 0u;
            keep[j] = false;
        }
    }
    threadgroup uint tgBuf[256];
    tgBuf[tid] = myCount;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 1u; stride < 256u; stride <<= 1u) {
        uint add = (tid >= stride) ? tgBuf[tid - stride] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tgBuf[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint excl = tgBuf[tid] - myCount;
    uint dst = blockOffsets[tgId] + excl;
    for (uint j = 0u; j < 4u; j++) {
        if (keep[j]) compactOrder[dst++] = vals[j];
    }
}

struct TriangleVertex {
    float4 position [[position]];
    float3 point;
    float3 color;
    float3 normal;
};

vertex TriangleVertex studioVertex(uint id [[vertex_id]],
                                   device const packed_float3 *xyz [[buffer(0)]],
                                   device const float4 *rgba [[buffer(1)]],
                                   constant float4x4 &model [[buffer(2)]],
                                   constant Camera &cam [[buffer(3)]],
                                   constant uint &flags [[buffer(4)]],
                                   device const packed_float3 *normals [[buffer(5)]]) {
    float3 p = (model * float4(float3(xyz[id]), 1)).xyz - cam.center.xyz;
    if (cam.surface.y > 0) {
        float3 key = keyDirection(cam.sun.xyz);
        p.xy -= (p.z - cam.up.w) * key.xy / key.z;
        p.z = cam.up.w;
    }
    float2 plane = float2(dot(p,cam.right.xyz), dot(p,cam.up.xyz));
    float depth = cam.back.w - dot(p,cam.back.xyz);
    float4 clip = float4(plane * (2 * cam.viewport.z / cam.viewport.xy), .001f * cam.center.w, depth);
    float3 n = float3(0);
    if (flags & 2u) {
        float3 m0 = model[0].xyz, m1 = model[1].xyz, m2 = model[2].xyz;
        float3x3 cof = float3x3(cross(m1, m2), cross(m2, m0), cross(m0, m1));
        float3 tn = cof * float3(normals[id]);
        float nl = length(tn);
        if (nl > 1e-6f) n = tn / nl;
    }
    return {clip, p, (flags & 1u) ? rgba[id].rgb : float3(.78f), n};
}

fragment float4 studioFragment(TriangleVertex in [[stage_in]], constant Camera &cam [[buffer(0)]]) {
    if (cam.surface.y > 0) return float4(0,0,0,.52f * cam.sun.w);
    if (cam.right.w > 0 && in.point.z < cam.up.w) discard_fragment();
    float3 n = dot(in.normal, in.normal) > 1e-6f ? normalize(in.normal) : normalize(cross(dfdx(in.point), dfdy(in.point)));
    float3 eye = normalize(cam.back.w * cam.back.xyz - in.point);
    if (dot(n,eye) < 0) n = -n;
    float3 color = in.color;
    if (cam.spaceLight.x > 0) {
        color *= cam.spaceLight.z * float3(.82,.9,1.2)
               + cam.spaceLight.y * saturate(dot(n, solarKey())) * float3(1,.91,.77);
        color += powr(saturate(1-dot(n,eye)),3.f) * cam.spaceLight.y * float3(.14,.22,.34);
    } else if (cam.sun.w > 0) {
        float3 direct = mix(float3(1,.65,.4),float3(1,.98,.95),smoothstep(0.f,.4f,cam.sun.z));
        direct = mix(float3(.5,.68,1),direct,smoothstep(-.24f,0.f,cam.sun.z));
        color *= mix(float3(1), float3(.69,.72,.79) + .76f*saturate(dot(n,keyDirection(cam.sun.xyz)))*direct, cam.sun.w);
    } else {
        color *= .65f + .45f * saturate(dot(n,normalize(float3(.7,-.4,.7))));
    }
    return float4(saturate(color),1);
}

// Metallic-roughness PBR material uniform matching TriangleMaterial in Swift.
// flags.x presence bits:
//   0: vertex colors   1: vertex normals  2: vertex UVs     3: face-varying UVs
//   4: vertex opacity  5: vertex metallic 6: vertex rough   7: vertex occlusion
//   8: vertex emissive 9: baseColorMap   10: metallicMap   11: roughnessMap
//  12: opacityMap     13: normalMap      14: occlusionMap  15: emissiveMap
//  16: baseColorFactor 17: opacityFactor 18: metallicFactor 19: roughnessFactor
//  20: emissiveFactor
// flags.y packed 2-bit channel selectors:
//   bits 0..1: metallic   bits 2..3: roughness   bits 4..5: opacity   bits 6..7: occlusion
// flags.z alphaMode: 0 = opaque, 1 = mask, 2 = blend translucent pass, 3 = blend solid pass
constant float PBR_SOLID_ALPHA = 254.5f / 255.0f;
struct PBRMaterialUniform {
    float4 baseColorOpacity; // xyz: baseColorFactor, w: opacityFactor
    float4 mrAoNormal;       // x: metallicFactor, y: roughnessFactor, z: occlusionStrength, w: normalScale
    float4 emissiveCutoff;   // xyz: emissiveFactor, w: alpha mask cutoff
    uint4 flags;
};
static_assert(sizeof(PBRMaterialUniform) == 64, "PBRMaterialUniform must be 64 bytes");

struct PBRVertex {
    float4 position [[position]];
    float3 point;
    float4 color;      // linear RGB + linear A
    float3 normal;
    float2 uv;
    float4 pbrScalars; // x: metallic, y: roughness, z: opacity, w: occlusion
    float3 emissive;
};

static float3 srgbToLinear(float3 c) {
    float3 lo = c / 12.92f;
    float3 hi = powr((max(c, 0.0f) + 0.055f) / 1.055f, 2.4f);
    return select(hi, lo, c <= 0.04045f);
}

static float3 linearToSrgb(float3 c) {
    c = saturate(c);
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * powr(c, 1.0f / 2.4f) - 0.055f;
    return select(hi, lo, c <= 0.0031308f);
}

// Khronos PBR Neutral tone mapper: preserves midtones close to 1:1 while
// gently compressing HDR specular peaks without hue shifts.
static float3 neutralToneMap(float3 color) {
    const float startCompression = 0.8f - 0.04f;
    const float desaturation = 0.15f;
    color = max(color, 0.0f);
    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08f ? x - 6.25f * x * x : 0.04f;
    color -= offset;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return max(color, 0.0f);
    float d = 1.0f - startCompression;
    float newPeak = 1.0f - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    float g = 1.0f - 1.0f / (desaturation * (peak - newPeak) + 1.0f);
    return saturate(mix(color, float3(newPeak), g));
}

static float pickChannel(float4 s, uint component) {
    if (component == 0u) return s.r;
    if (component == 1u) return s.g;
    if (component == 2u) return s.b;
    return s.a;
}

// Screen-space cotangent frame for bottom-left UVs (+U right, +V up).
// Multiplying T and B by sign(dot(cross(dp1, dp2), N)) recovers true (+U, +V)
// world axes under both Metal's inverted screen Y and mirrored UVs.
static float3 perturbNormal(float3 N, float3 p, float2 uv, float3 mapSample, float normalScale) {
    float3 mapN = (mapSample * 2.0f - 1.0f) * float3(normalScale, normalScale, 1.0f);
    float ml = length(mapN);
    if (ml <= 1e-6f) return N;
    mapN /= ml;
    float3 dp1 = dfdx(p);
    float3 dp2 = dfdy(p);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float maxLenSq = max(dot(T, T), dot(B, B));
    if (maxLenSq <= 1e-12f || !isfinite(maxLenSq)) return N;
    float orient = dot(cross(dp1, dp2), N) < 0.0f ? -1.0f : 1.0f;
    float invMax = orient * rsqrt(maxLenSq);
    float3 perturbed = T * (invMax * mapN.x) + B * (invMax * mapN.y) + N * mapN.z;
    float pl = length(perturbed);
    return (pl > 1e-6f && isfinite(pl)) ? (perturbed / pl) : N;
}

// Energy-conserving Cook-Torrance GGX direct BRDF with height-correlated Smith visibility.
static float3 pbrEvalDirect(float3 N, float3 V, float3 L, float3 lightRadiance,
                            float3 baseColor, float metallic, float roughness, float3 F0) {
    float NdotL = saturate(dot(N, L));
    if (NdotL <= 0.0f) return float3(0.0f);
    float NdotV = max(dot(N, V), 1e-4f);
    float3 H = normalize(V + L);
    float NdotH = saturate(dot(N, H));
    float VdotH = saturate(dot(V, H));
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(M_PI_F * denom * denom, 1e-7f);
    float ggxV = NdotL * sqrt(NdotV * NdotV * (1.0f - a2) + a2);
    float ggxL = NdotV * sqrt(NdotL * NdotL * (1.0f - a2) + a2);
    float Vis = 0.5f / max(ggxV + ggxL, 1e-6f);
    float3 F = F0 + (1.0f - F0) * powr(1.0f - VdotH, 5.0f);
    float3 diffuse = (1.0f - F) * (1.0f - metallic) * baseColor * (1.0f / M_PI_F);
    float3 specular = D * Vis * F;
    return (diffuse + specular) * lightRadiance * NdotL;
}

// Analytical split-sum DFG approximation (Lazarov / Karis).
static float2 pbrEnvBRDF(float roughness, float NdotV) {
    const float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
    const float4 c1 = float4(1.0f, 0.0425f, 1.04f, -0.04f);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28f * NdotV)) * r.x + r.y;
    return float2(-1.04f, 1.04f) * a004 + r.zw;
}

static float3 pbrEnvRadiance(float3 dir, float roughness, constant Camera &cam) {
    float z = dir.z;
    float sharp = powr(1.0f - roughness, 2.0f);
    if (cam.spaceLight.x > 0) {
        float3 key = solarKey();
        float3 base = cam.spaceLight.z * float3(0.18f, 0.24f, 0.38f);
        float sunLobe = powr(saturate(dot(dir, key)), mix(2.0f, 96.0f, sharp)) * mix(0.2f, 2.2f, sharp);
        float planetBounce = saturate(dot(dir, normalize(float3(-1.0f, 0.36f, -0.21f))));
        return base + cam.spaceLight.y * float3(1.0f, 0.90f, 0.74f) * sunLobe
                    + float3(0.08f, 0.20f, 0.36f) * planetBounce * (0.35f + 0.65f * cam.spaceLight.z);
    }
    if (cam.sun.w > 0) {
        float day = smoothstep(0.0f, 0.38f, cam.sun.z);
        float twilight = smoothstep(-0.24f, 0.0f, cam.sun.z);
        float3 key = keyDirection(cam.sun.xyz);
        float3 skyZenith = mix(float3(0.02f, 0.035f, 0.09f), float3(0.14f, 0.32f, 0.68f), twilight);
        skyZenith = mix(skyZenith, float3(0.18f, 0.45f, 0.88f), day);
        float3 horizon = mix(float3(0.08f, 0.12f, 0.22f), float3(0.66f, 0.46f, 0.40f), twilight);
        horizon = mix(horizon, float3(0.76f, 0.86f, 0.96f), day);
        float3 ground = mix(float3(0.04f, 0.05f, 0.08f), float3(0.26f, 0.24f, 0.21f), twilight);
        ground = mix(ground, float3(0.32f, 0.31f, 0.29f), day);
        float3 env = z >= 0.0f
            ? mix(horizon, skyZenith, smoothstep(0.0f, 0.75f, z))
            : mix(horizon, ground, smoothstep(0.0f, 0.55f, -z));
        float3 sunCol = mix(float3(0.45f, 0.62f, 1.0f), float3(1.0f, 0.65f, 0.40f), twilight);
        sunCol = mix(sunCol, float3(1.0f, 0.97f, 0.92f), day);
        float lobe = powr(saturate(dot(dir, key)), mix(2.0f, 96.0f, sharp)) * mix(0.18f, 2.0f, sharp);
        float3 earthEnv = env + sunCol * lobe * (0.25f + 0.75f * day);
        float3 neutralEnv = mix(float3(0.22f, 0.23f, 0.26f), float3(0.72f, 0.74f, 0.78f), 0.5f + 0.5f * z);
        return mix(neutralEnv, earthEnv, cam.sun.w);
    }
    // Studio / neutral preset: overhead softbox, rim card, and warm ground bounce.
    float3 ground = float3(0.16f, 0.16f, 0.18f);
    float3 horizon = float3(0.46f, 0.48f, 0.52f);
    float3 zenith = float3(0.86f, 0.89f, 0.95f);
    float3 env = z >= 0.0f
        ? mix(horizon, zenith, smoothstep(0.0f, 0.8f, z))
        : mix(horizon, ground, smoothstep(0.0f, 0.7f, -z));
    float3 key = normalize(float3(0.7f, -0.4f, 0.7f));
    float3 rim = normalize(float3(-0.75f, 0.55f, 0.35f));
    env += float3(1.0f, 0.98f, 0.95f) * powr(saturate(dot(dir, key)), mix(3.0f, 64.0f, sharp)) * mix(0.2f, 1.8f, sharp);
    env += float3(0.78f, 0.86f, 1.0f) * powr(saturate(dot(dir, rim)), mix(3.0f, 32.0f, sharp)) * mix(0.15f, 0.9f, sharp);
    return env;
}

static float3 pbrEnvIrradiance(float3 N, constant Camera &cam) {
    float hemi = 0.5f + 0.5f * N.z;
    if (cam.spaceLight.x > 0) {
        return cam.spaceLight.z * mix(float3(0.20f, 0.25f, 0.38f), float3(0.48f, 0.56f, 0.78f), hemi);
    }
    if (cam.sun.w > 0) {
        float day = smoothstep(0.0f, 0.38f, cam.sun.z);
        float twilight = smoothstep(-0.24f, 0.0f, cam.sun.z);
        float3 sky = mix(float3(0.06f, 0.09f, 0.19f), float3(0.68f, 0.50f, 0.44f), twilight);
        sky = mix(sky, float3(0.78f, 0.88f, 1.0f), day);
        float3 ground = mix(float3(0.04f, 0.05f, 0.08f), float3(0.26f, 0.23f, 0.20f), twilight);
        ground = mix(ground, float3(0.32f, 0.31f, 0.28f), day);
        float3 earthIrr = mix(ground, sky, hemi);
        float3 neutralIrr = mix(float3(0.30f, 0.31f, 0.34f), float3(0.68f, 0.70f, 0.74f), hemi);
        return mix(neutralIrr, earthIrr, cam.sun.w);
    }
    return mix(float3(0.28f, 0.29f, 0.32f), float3(0.72f, 0.75f, 0.82f), hemi);
}

vertex PBRVertex pbrVertex(uint id [[vertex_id]],
                           device const packed_float3 *xyz [[buffer(0)]],
                           device const float4 *rgba [[buffer(1)]],
                           constant float4x4 &model [[buffer(2)]],
                           constant Camera &cam [[buffer(3)]],
                           constant PBRMaterialUniform &mat [[buffer(4)]],
                           device const packed_float3 *normals [[buffer(5)]],
                           device const packed_float2 *uvs [[buffer(6)]],
                           device const half4 *pbrScalars [[buffer(7)]],
                           device const packed_float3 *emissive [[buffer(8)]],
                           device const uint *indices [[buffer(9)]]) {
    uint f = mat.flags.x;
    bool faceVarying = (f & (1u << 3)) != 0u;
    uint vID = faceVarying ? indices[id] : id;
    float3 p = (model * float4(float3(xyz[vID]), 1.0f)).xyz - cam.center.xyz;
    if (cam.surface.y > 0) {
        float3 key = keyDirection(cam.sun.xyz);
        p.xy -= (p.z - cam.up.w) * key.xy / key.z;
        p.z = cam.up.w;
    }
    float2 plane = float2(dot(p, cam.right.xyz), dot(p, cam.up.xyz));
    float depth = cam.back.w - dot(p, cam.back.xyz);
    float4 clip = float4(plane * (2.0f * cam.viewport.z / cam.viewport.xy), 0.001f * cam.center.w, depth);
    float4 col = (f & (1u << 0)) ? float4(srgbToLinear(rgba[vID].rgb), rgba[vID].a) : float4(1.0f);
    float3 n = float3(0.0f);
    if (f & (1u << 1)) {
        float3 m0 = model[0].xyz, m1 = model[1].xyz, m2 = model[2].xyz;
        float3x3 cof = float3x3(cross(m1, m2), cross(m2, m0), cross(m0, m1));
        float3 tn = cof * float3(normals[vID]);
        float nl = length(tn);
        if (nl > 1e-6f) n = tn / nl;
    }
    float2 uv = faceVarying ? float2(uvs[id]) : ((f & (1u << 2)) ? float2(uvs[vID]) : float2(0.0f));
    float4 scalars = (f & ((1u << 4) | (1u << 5) | (1u << 6) | (1u << 7)))
        ? float4(pbrScalars[vID])
        : float4(0.0f, 1.0f, 1.0f, 1.0f);
    float3 emit = (f & (1u << 8)) ? float3(emissive[vID]) : float3(0.0f);
    return {clip, p, col, n, uv, scalars, emit};
}

fragment float4 pbrFragment(PBRVertex in [[stage_in]],
                            constant Camera &cam [[buffer(0)]],
                            constant PBRMaterialUniform &mat [[buffer(1)]],
                            texture2d<float> texBase [[texture(0)]],
                            texture2d<float> texMetallic [[texture(1)]],
                            texture2d<float> texRoughness [[texture(2)]],
                            texture2d<float> texOpacity [[texture(3)]],
                            texture2d<float> texNormal [[texture(4)]],
                            texture2d<float> texOcclusion [[texture(5)]],
                            texture2d<float> texEmissive [[texture(6)]]) {
    constexpr sampler pbrSampler(coord::normalized, address::repeat,
                                 filter::linear, mip_filter::linear, max_anisotropy(8));
    if (cam.right.w > 0 && in.point.z < cam.up.w) discard_fragment();
    uint f = mat.flags.x;
    uint ch = mat.flags.y;
    uint alphaMode = mat.flags.z;
    // Flip V for Metal's top-left texture origin; cotangent frame uses unflipped bottom-left in.uv.
    float2 st = float2(in.uv.x, 1.0f - in.uv.y);

    // Resolve linear opacity with strict precedence and no double opacity.
    float alpha = 1.0f;
    if (alphaMode != 0u) {
        if (f & (1u << 12)) {
            alpha = pickChannel(texOpacity.sample(pbrSampler, st), (ch >> 4) & 3u);
            if (f & (1u << 17)) alpha *= mat.baseColorOpacity.w;
        } else if (f & (1u << 4)) {
            alpha = saturate(in.pbrScalars.z);
            if (f & (1u << 17)) alpha *= mat.baseColorOpacity.w;
        } else if (f & (1u << 0)) {
            alpha = saturate(in.color.a);
            if (f & (1u << 17)) alpha *= mat.baseColorOpacity.w;
        } else if (f & (1u << 17)) {
            alpha = mat.baseColorOpacity.w;
        }
    }
    if (alphaMode == 1u && alpha < mat.emissiveCutoff.w) discard_fragment();
    if (alphaMode == 3u && alpha < PBR_SOLID_ALPHA) discard_fragment();
    if (alphaMode == 2u && (alpha <= 0.0f || alpha >= PBR_SOLID_ALPHA)) discard_fragment();
    if (cam.surface.y > 0) {
        float shadowAlpha = (alphaMode == 2u) ? (0.52f * cam.sun.w * alpha) : (0.52f * cam.sun.w);
        if (shadowAlpha <= 0.0f) discard_fragment();
        return float4(0.0f, 0.0f, 0.0f, shadowAlpha);
    }

    float3 baseColor = (f & (1u << 9))
        ? texBase.sample(pbrSampler, st).rgb
        : ((f & (1u << 0)) ? max(in.color.rgb, 0.0f) : float3(1.0f));
    if (f & (1u << 16)) baseColor *= mat.baseColorOpacity.rgb;
    baseColor = saturate(baseColor);

    float metallic = 0.0f;
    if (f & (1u << 10)) {
        metallic = pickChannel(texMetallic.sample(pbrSampler, st), ch & 3u);
        if (f & (1u << 18)) metallic *= mat.mrAoNormal.x;
    } else if (f & (1u << 5)) {
        metallic = in.pbrScalars.x;
        if (f & (1u << 18)) metallic *= mat.mrAoNormal.x;
    } else if (f & (1u << 18)) {
        metallic = mat.mrAoNormal.x;
    }
    metallic = saturate(metallic);

    float roughness = 1.0f;
    if (f & (1u << 11)) {
        roughness = pickChannel(texRoughness.sample(pbrSampler, st), (ch >> 2) & 3u);
        if (f & (1u << 19)) roughness *= mat.mrAoNormal.y;
    } else if (f & (1u << 6)) {
        roughness = in.pbrScalars.y;
        if (f & (1u << 19)) roughness *= mat.mrAoNormal.y;
    } else if (f & (1u << 19)) {
        roughness = mat.mrAoNormal.y;
    }
    roughness = clamp(roughness, 0.045f, 1.0f);

    float rawAO = 1.0f;
    if (f & (1u << 14)) {
        rawAO = pickChannel(texOcclusion.sample(pbrSampler, st), (ch >> 6) & 3u);
    } else if (f & (1u << 7)) {
        rawAO = in.pbrScalars.w;
    }
    float ao = saturate(mix(1.0f, saturate(rawAO), mat.mrAoNormal.z));

    float3 emissive = float3(0.0f);
    if (f & (1u << 15)) {
        emissive = texEmissive.sample(pbrSampler, st).rgb;
        if (f & (1u << 20)) emissive *= mat.emissiveCutoff.xyz;
    } else if (f & (1u << 8)) {
        emissive = max(in.emissive, 0.0f);
        if (f & (1u << 20)) emissive *= mat.emissiveCutoff.xyz;
    } else if (f & (1u << 20)) {
        emissive = mat.emissiveCutoff.xyz;
    }

    float3 geoN = cross(dfdx(in.point), dfdy(in.point));
    float geoLen = length(geoN);
    float3 baseN = dot(in.normal, in.normal) > 1e-6f
        ? normalize(in.normal)
        : (geoLen > 1e-12f ? (geoN / geoLen) : float3(0.0f, 0.0f, 1.0f));
    float3 V = normalize(cam.back.w * cam.back.xyz - in.point);
    if (dot(baseN, V) < 0.0f) baseN = -baseN;
    float3 N = baseN;
    if (f & (1u << 13)) {
        N = perturbNormal(baseN, in.point, in.uv, texNormal.sample(pbrSampler, st).rgb, mat.mrAoNormal.w);
    }
    float NdotV = max(dot(N, V), 1e-4f);
    float3 R = reflect(-V, N);
    float3 F0 = mix(float3(0.04f), baseColor, metallic);

    float3 color = float3(0.0f);
    if (cam.spaceLight.x > 0) {
        color += pbrEvalDirect(N, V, solarKey(), cam.spaceLight.y * float3(2.8f, 2.55f, 2.15f),
                               baseColor, metallic, roughness, F0);
    } else if (cam.sun.w > 0) {
        float3 directCol = mix(float3(1.0f, 0.65f, 0.40f), float3(1.0f, 0.98f, 0.95f), smoothstep(0.0f, 0.4f, cam.sun.z));
        directCol = mix(float3(0.50f, 0.68f, 1.0f), directCol, smoothstep(-0.24f, 0.0f, cam.sun.z));
        float3 studioKey = normalize(float3(0.7f, -0.4f, 0.7f));
        color += mix(
            pbrEvalDirect(N, V, studioKey, float3(2.2f, 2.15f, 2.08f), baseColor, metallic, roughness, F0),
            pbrEvalDirect(N, V, keyDirection(cam.sun.xyz), directCol * 2.8f, baseColor, metallic, roughness, F0),
            cam.sun.w
        );
    } else {
        float3 key = normalize(float3(0.7f, -0.4f, 0.7f));
        float3 rim = normalize(float3(-0.75f, 0.55f, 0.35f));
        color += pbrEvalDirect(N, V, key, float3(2.4f, 2.35f, 2.28f), baseColor, metallic, roughness, F0);
        color += pbrEvalDirect(N, V, rim, float3(0.55f, 0.62f, 0.74f), baseColor, metallic, roughness, F0);
    }

    float2 envBRDF = pbrEnvBRDF(roughness, NdotV);
    float3 F90 = float3(saturate(max(max(F0.r, F0.g), F0.b) * 50.0f));
    float3 kS = F0 * envBRDF.x + F90 * envBRDF.y;
    float3 kD = (1.0f - kS) * (1.0f - metallic);
    float specAO = saturate(powr(NdotV + ao, exp2(-16.0f * roughness - 1.0f)) - 1.0f + ao);
    color += kD * baseColor * pbrEnvIrradiance(N, cam) * ao;
    color += kS * pbrEnvRadiance(R, roughness, cam) * specAO;
    color += emissive;

    float3 srgb = linearToSrgb(neutralToneMap(color));
    if (alphaMode == 2u) {
        return float4(srgb * alpha, alpha);
    }
    return float4(srgb, 1.0f);
}

struct Raster {
    float4 position [[position]];
    float2 uv;
    float4 color;
};

vertex Raster gaussianVertex(uint vertexID [[vertex_id]], uint instance [[instance_id]],
                             device const Projected *points [[buffer(0)]], device const uint *order [[buffer(1)]]) {
    Projected g = points[order[instance]];
    float opacity = float(g.colorOpacity.w);
    // Exact 8-bit tight quad extent: outside sqrt(2*ln(opacity*255)), alpha < 1/255.
    float extent = min(3.f, sqrt(max(0.f, 2.f * log(opacity * 255.f))));
    float2 uv = (float2(vertexID & 1, vertexID >> 1) * 2.f - 1.f) * extent;
    float2 pos = g.center + uv.x * float2(g.axisX) + uv.y * float2(0.f, float(g.axisY));
    return {float4(pos, g.depth, 1), uv, float4(float3(g.colorOpacity.xyz), opacity)};
}

vertex Raster shadowVertex(uint vertexID [[vertex_id]], uint instance [[instance_id]],
                           device const ShadowPoint *points [[buffer(0)]]) {
    ShadowPoint g = points[instance];
    float opacity = float(g.axesOpacity.w);
    float extent = min(3.f, sqrt(max(0.f, 2.f * log(opacity * 255.f))));
    float2 uv = (float2(vertexID & 1, vertexID >> 1) * 2.f - 1.f) * extent;
    float2 pos = g.center + uv.x * float2(g.axesOpacity.xy) + uv.y * float2(0.f, float(g.axesOpacity.z));
    return {float4(pos, g.depth, 1), uv, float4(0, 0, 0, opacity)};
}

fragment float4 gaussianFragment(Raster in [[stage_in]]) {
    float r2 = dot(in.uv, in.uv);
    if (r2 > 9) discard_fragment();
    float alpha = min(0.99f, in.color.a * exp(-0.5f * r2));
    if (alpha < 1.f / 255.f) discard_fragment();
    return float4(in.color.rgb * alpha, alpha);
}

// A fullscreen triangle reconstructs the Z-up world ray, without camera translation.
vertex float4 duskVertex(uint index [[vertex_id]]) {
    return float4(index == 1 ? 3.f : -1.f, index == 2 ? 3.f : -1.f, 0, 1);
}

static float duskHash(float2 p) {
    float3 v = fract(p.xyx * float3(.1031, .1030, .0973));
    v += dot(v, v.yzx + 33.33f);
    return fract((v.x + v.y) * v.z);
}

static float duskNoise(float2 p) {
    float2 i = floor(p), f = fract(p);
    f = f * f * (3 - 2 * f);
    return mix(mix(duskHash(i), duskHash(i + float2(1,0)), f.x),
               mix(duskHash(i + float2(0,1)), duskHash(i + 1), f.x), f.y);
}

// Sample noise on a unit sphere so no longitude seam or polar singularity is visible.
static float spaceNoise(float3 p) {
    float2 shift = float2(37,19);
    float2 base = p.xy + floor(p.z) * shift;
    return mix(duskNoise(base), duskNoise(base + shift), smoothstep(0.f,1.f,fract(p.z)));
}

static float dust(float3 p) {
    return .52f*spaceNoise(p) + .27f*spaceNoise(p*2.13f)
         + .14f*spaceNoise(p*4.71f) + .07f*spaceNoise(p*10.2f);
}

static float3 starLayer(float3 ray, float frequency, float density, float pixelSize) {
    float3 p = ray * frequency;
    float3 cell = floor(p);
    float seed = duskHash(cell.xy + cell.z * float2(13,79));
    if (seed >= density) return 0;
    float3 delta = fract(p) - .5f;
    float radius = clamp(pixelSize * frequency, .085f, .42f);
    float brightness = exp(-dot(delta,delta) * 4.f / (radius*radius));
    return mix(float3(.58,.77,1),float3(1,.84,.62),fract(seed*71)) * brightness;
}

static float3 spaceSky(float3 ray, float pixelSize, float4 nebula, float radius, float2 lighting) {
    float3 key = solarKey();
    float band = dot(ray, normalize(float3(.09,-.4,1)));
    float swirl = dust(ray*4 + 12);
    float clouds = dust(ray*15 + 3*swirl);
    float lane = exp(-17.f * powr(abs(band + .42f*(swirl-.5f)), 2.f));
    float3 sky = float3(.005,.008,.025) + nebula.rgb * lane *
                 (.1f + smoothstep(.3f,.88f,clouds)) * (.35f + swirl);
    sky += starLayer(ray, 79, nebula.w, pixelSize)
         + starLayer(ray, 213, nebula.w, pixelSize);
    float d = distance(ray,key);
    sky += lighting.x * float3(1,.86,.65) * (.33f*exp(-13*d) + .65f*exp(-65*d)
           + 1-smoothstep(.017f-pixelSize,.017f+pixelSize,d));

    // The sphere center lies one unit away. The front intersection occludes stars.
    if (radius > 0) {
        float3 center = normalize(float3(-1,.36,-.21));
        float along = dot(center,ray);
        float3 offset = along * ray - center;
        float edge = length(offset) - radius;
        if (along > 0 && edge < .08f) {
            float3 air = float3(.18,.62,1);
            sky += air * .46f * exp(-90.f*abs(edge));
            if (edge < pixelSize) {
                float3 n = normalize(offset - ray * sqrt(max(0.f,radius*radius-dot(offset,offset))));
                float continents = dust(n*4 + 7);
                float vapor = dust(n*13 + continents*3);
                float3 terrain = mix(float3(.025,.13,.32),float3(.23,.38,.35),
                                     smoothstep(.48f,.55f,continents));
                terrain = mix(terrain,float3(.93,.97,1),smoothstep(.52f,.76f,vapor));
                float lambert = saturate(dot(n,key));
                float rim = powr(saturate(1-dot(n,-ray)), 3.f);
                float3 planet = terrain * (.25f*lighting.y + lighting.x*lambert)
                              + air * rim * (.24f+lighting.x*lambert);
                sky = mix(planet,sky,smoothstep(-pixelSize,pixelSize,edge));
            }
        }
    }
    return sky;
}

fragment half4 duskSky(float4 pixel [[position]], constant Camera &cam [[buffer(0)]],
                       constant float4 *uniforms [[buffer(1)]], texture2d<float> city [[texture(0)]],
                       texture2d<float> reflection [[texture(1)]]) {
    constexpr sampler linearClamp(filter::linear, address::clamp_to_edge);
    float2 st = pixel.xy / cam.viewport.xy;
    float2 uv = (pixel.xy - .5f * cam.viewport.xy) / cam.viewport.z;
    float3 ray = normalize(uv.x * cam.right.xyz - uv.y * cam.up.xyz - cam.back.xyz);
    float4 environment = uniforms[0];
    if (environment.w > 0) {
        float3 backdrop = 0;
        if (environment.w == 1) {
            backdrop = spaceSky(ray, 1.f/cam.viewport.z, uniforms[1], uniforms[2].x, cam.spaceLight.yz);
        } else if (environment.w == 2) {
            backdrop = mix(float3(.14,.15,.19), float3(.76,.76,.79), exp(-3*dot(uv,uv)));
        }
        float4 object = city.read(uint2(pixel.xy));
        return half4(half3(object.rgb + backdrop * (1-object.a)),1);
    }
    float h = ray.z;
    float time = environment.x;
    float3 sun = float3(.96f, -.28f, 0) * environment.y + float3(.168f,.576f,.8f) * environment.z;
    float day = smoothstep(.0f,.38f,sun.z);
    float twilight = smoothstep(-.24f,.0f,sun.z);
    float night = 1 - twilight;
    float warmth = twilight * (1 - day);
    float glow = pow(saturate(dot(ray,sun)), 5.f);
    float3 amber = mix(float3(1,.68,.46), float3(1,.42,.26), .5f-.5f*environment.y);
    float3 horizon = mix(float3(.075,.12,.24), mix(float3(.60,.43,.68), amber, glow), twilight);
    horizon = mix(horizon,float3(.79,.9,.98),day);
    float3 upper = mix(float3(.012,.022,.085),float3(.12,.28,.68),twilight);
    upper = mix(upper,float3(.21,.56,.93),day);
    float3 sky = mix(horizon,upper,smoothstep(0.f,.35f,h));
    sky = mix(sky,mix(float3(.005,.01,.045),float3(.05,.25,.66),day),smoothstep(.24f,.8f,h));

    // Project onto a plane above the observer. Fade the dense horizon before aliasing.
    if (night > 0 && h > .09f) {
        float2 grid = ray.xy * 36 / (h + .3f);
        float seed = duskHash(floor(grid));
        float star = 1 - smoothstep(.015f,.12f,length(fract(grid)-.5f));
        sky += night * smoothstep(.09f,.36f,h) * step(.96f,seed) * star * .85f;
    }
    float width = 1.f / cam.viewport.z;
    float solarDistance = distance(ray,sun);
    float3 light = mix(float3(1,.75,.41),float3(1,.98,.91),day);
    sky += light * twilight * (.31f * exp(-9.f*solarDistance) + .45f * exp(-36.f*solarDistance));
    sky = mix(sky, light, twilight * (1 - smoothstep(.034f-width,.034f+width,solarDistance)));

    float3 moon = normalize(float3(-1,-.33,.19));
    float disc = 1 - smoothstep(.029f-width,.029f+width,distance(ray,moon));
    float shade = smoothstep(.029f-width,.029f+width,distance(ray,normalize(moon+float3(0,-.013,.009))));
    sky += night * .12f * exp(-19.f * distance(ray,moon));
    sky = mix(sky, float3(.94,.96,1), disc * shade * night);

    // World-space cloud bands stay continuous across the orbit seam.
    float2 p = ray.xy * 5 + ray.z * float2(2,28);
    float cloud = .56f*duskNoise(p) + .29f*duskNoise(p*2.1f) + .15f*duskNoise(p*5.2f);
    float3 mist = mix(float3(.09,.12,.24),float3(.98,.99,1),day);
    mist = mix(mist,mix(float3(.99,.6,.72),amber,glow),warmth);
    sky = mix(sky, mist, smoothstep(.48f,.84f,cloud) * (1 - smoothstep(.1f,.49f,h)) * .66f);

    int surfaceID = int(cam.surface.x);
    float3 eye = cam.back.xyz * (cam.back.w / cam.center.w);
    float heightAbovePlane = eye.z - cam.up.w / cam.center.w;
    if (h < 0 && heightAbovePlane > 0 && surfaceID != SkyOnly) {
        float depth = heightAbovePlane / max(-h, .001f);
        float2 surface = eye.xy + depth * ray.xy;
        if (surfaceID != Water) {
            float3 base = surfaceID == Sand ? float3(.91,.76,.54) :
                          surfaceID == Grass ? float3(.28,.44,.21) : float3(.61,.59,.56);
            float grain = .65f*duskNoise(surface*8) + .35f*duskNoise(surface*68);
            float contrast = surfaceID == Grass ? .48f : .17f;
            base *= 1 + contrast * (grain - .5f) * (1 - smoothstep(2.f,9.f,depth));
            float shade = 0;
            if (cam.sun.w > 0) {
                float2 blur = 2.f / cam.viewport.xy;
                shade = .6f * reflection.sample(linearClamp, st, level(0)).a
                      + .1f * (reflection.sample(linearClamp, st+blur, level(0)).a
                              + reflection.sample(linearClamp, st-blur, level(0)).a
                              + reflection.sample(linearClamp, st+float2(blur.x,-blur.y), level(0)).a
                              + reflection.sample(linearClamp, st+float2(-blur.x,blur.y), level(0)).a);
            }
            float3 lit = mix(float3(.16,.23,.42), float3(1,.72,.55), twilight);
            lit = mix(lit,float3(1),day);
            base *= mix(float3(1), lit * (1 - .54f*shade), cam.sun.w);
            sky = mix(base, horizon, exp(14.f*h));
        } else {
            // Fade unresolved ripples toward the horizon to prevent shimmer during orbit.
            float visibility = 1 - smoothstep(3.f,14.f,depth);
            float swell = duskNoise(surface * float2(32,9) + time * float2(.55,-.17)) - .5f;
            float chop = duskNoise(surface * float2(95,22) + time * float2(-1.1,.31)) - .5f;
            float ripple = (.64f * swell + .56f * chop) * visibility;
            float3 water = mix(float3(.018,.12,.19), float3(.07,.32,.38), .5f + ripple);
            water *= mix(.28f,1.f,twilight) + .43f * day;
            // Distort the reflected sky lights with the same ripples as the city.
            float3 mirror = float3(ray.xy, -h);
            float3 glint = normalize(mirror + float3(.06f*chop, .09f*ripple, .24f*ripple));
            float sunPath = exp(-16.f*distance(glint,sun)) * twilight;
            float moonPath = exp(-20.f*distance(glint,moon)) * night;
            water += (light*sunPath + float3(.44,.62,1)*moonPath) * (1.2f + ripple);
            water = mix(water, horizon, (.46f + .4f*ripple) * exp(14.f*h));
            float2 offset = float2(.014f * chop * visibility, .078f * ripple);
            float4 reflected = reflection.sample(linearClamp, st + offset, level(0));
            float strength = .68f * pow(saturate(1 + h), 1.25f);
            // The transparent splat pass already premultiplied the reflected light.
            water = water * (1 - strength * reflected.a)
                  + strength * reflected.rgb * float3(.85,.94,1);
            sky = mix(water, sky, smoothstep(-.006f,0.f,h));
        }
    }
    float4 foreground = city.read(uint2(pixel.xy));
    // Grade only the composite. Cached layers and exported SH colors stay intact.
    float3 tint = mix(float3(.56,.67,.91),float3(1),twilight);
    foreground.rgb *= mix(float3(1), tint, cam.sun.w);
    return half4(half3(foreground.rgb + sky * (1 - foreground.a)), 1);
}
