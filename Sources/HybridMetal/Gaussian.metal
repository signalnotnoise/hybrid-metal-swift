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
    float2 center, axisX, axisY;
    uint bin;
    float opacity;
    float4 rgb;
};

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

// Real spherical harmonics in the coefficient order used by 3D Gaussian PLY.
static float3 shade(device const packed_float3 *c, uint count, float3 direction) {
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
    float2 center, axisX, axisY;
    float depth, opacity;
};

kernel void projectGaussians(device const packed_float3 *positions [[buffer(0)]],
                             device const packed_float3 *scales [[buffer(1)]],
                             device const float4 *rotations [[buffer(2)]],
                             device const float *opacity [[buffer(3)]],
                             device const packed_float3 *sh [[buffer(4)]],
                             device void *output [[buffer(5)]],
                             device atomic_uint *bins [[buffer(6)]],
                             constant Camera &cam [[buffer(7)]],
                             constant GaussianTransform &transform [[buffer(8)]],
                             constant uint &baseOffset [[buffer(9)]],
                             uint localIndex [[thread_position_in_grid]]) {
    uint i = baseOffset + localIndex;
    float4 entityRotation = transform.rotation;
    float3 p = transform.translationScale.w
                   * rotateByQuaternion(float3(positions[i]), entityRotation)
               + transform.translationScale.xyz - cam.center.xyz;
    bool shadow = compactShadow || cam.surface.y > 0;
    float3 key = cam.spaceLight.x > 0 ? solarKey() : keyDirection(cam.sun.xyz);
    float2 shear = key.xy / key.z;
    float height = p.z - cam.up.w;
    if (shadow) {
        p.xy -= height * shear;
        p.z = cam.up.w;
    }
    float z = dot(p, cam.back.xyz);
    float depth = cam.back.w - z;
    device Projected *out = static_cast<device Projected *>(output);
    if (!compactShadow) out[i].opacity = 0;
    if (!(depth > 0.001f * cam.center.w && opacity[i] > 1.f/255)) return;

    float2 plane = float2(dot(p, cam.right.xyz), dot(p, cam.up.xyz)) / depth;
    float2 pixel = plane * cam.viewport.z;
    // Transform the two perspective Jacobian rows into local ellipsoid space.
    // Inputs use unit quaternions in wxyz order. Use the inverse rotation.
    float4 q = composeQuaternion(entityRotation, rotations[i]);
    float3 v = -q.yzw;
    float3 s = float3(scales[i]) * transform.translationScale.w * (cam.viewport.z / depth);
    float3 a = cam.right.xyz + plane.x * cam.back.xyz;
    float3 b = cam.up.xyz + plane.y * cam.back.xyz;
    if (shadow) {
        // Apply the ground projection to the covariance as well as the center.
        a.z = -dot(a.xy, shear);
        b.z = -dot(b.xy, shear);
    }
    a = s * (a + 2 * cross(v, cross(v, a) + q.x*a));
    b = s * (b + 2 * cross(v, cross(v, b) + q.x*b));
    float xx = dot(a,a) + 0.3f, yy = dot(b,b) + 0.3f, xy = dot(a,b);
    if (any(abs(pixel) > 0.5f * cam.viewport.xy + 3 * sqrt(float2(xx, yy)))) return;
    // Animated-mode distance LOD (coverage-preserving): only cull splats
    // that are both below the projected-size threshold (lod.x) and below
    // the opacity floor (lod.y). Splats at or above the floor are always
    // kept, however small they project: dense surfaces are built from
    // many sub-pixel splats whose accumulated coverage is the image. The
    // main view uses conservative values; the quarter-resolution
    // reflection/shadow view uses more aggressive ones.
    // `out[i].opacity` is still 0 here and no bin is counted, so the
    // histogram, scan, and ordering kernels stay in sync on culled splats.
    if (transform.lod.x > 0.f && sqrt(max(xx, yy)) < transform.lod.x
        && opacity[i] < transform.lod.y) return;

    // Cholesky factor of projected covariance maps a unit disc onto the ellipse.
    float l = sqrt(xx), m = xy / l;
    float2 ndc = 2.f / cam.viewport.xy;
    if (compactShadow) {
        float alpha = opacity[i] * (.7f * exp(-.6f * max(0.f,height) / cam.center.w));
        if (alpha <= 0) return;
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
            ndc * pixel, ndc * float2(l, m), ndc * float2(0, sqrt(max(0.f, yy-m*m))),
            .001f * cam.center.w / depth, alpha
        };
        return;
    }
    uint count = uint(cam.viewport.w);
    out[i].center = ndc * pixel;
    out[i].axisX = ndc * float2(l, m);
    out[i].axisY = ndc * float2(0, sqrt(max(0.f, yy-m*m)));
    out[i].opacity = opacity[i];
    if (shadow) {
        out[i].rgb = 0;
        out[i].opacity *= .7f * exp(-.6f * max(0.f,height) / cam.center.w);
        if (out[i].opacity <= 0) return;
    } else {
        float3 view = normalize(cam.back.w*cam.back.xyz - p);
        // SH coefficients stay in splat-local space: evaluate with the view
        // direction rotated by the inverse entity rotation.
        float4 inverseRotation = float4(entityRotation.x, -entityRotation.yzw);
        float3 color = shade(sh + i*count, count, rotateByQuaternion(-view, inverseRotation));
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
        out[i].rgb = float4(saturate(color), 1);
    }
    if (cam.right.w > 0) {
        float haze = .25f * smoothstep(-.38f,.85f,-z / cam.center.w);
        out[i].rgb.xyz = mix(out[i].rgb.xyz, float3(.64,.59,.72), haze);
        // Feather the waterline in world space, independent of orbit and zoom.
        float elevation = (p.z - cam.up.w) / cam.right.w;
        out[i].opacity *= smoothstep(-.012f, .029f, elevation);
        if (out[i].opacity == 0) return; // Keep bin counts in sync with orderGaussians.
        out[i].rgb.xyz = mix(float3(.045,.2,.28), out[i].rgb.xyz, smoothstep(-.008f,.05f,elevation));
    }
    uint bin = uint(saturate(0.5f + 0.5f*z/cam.center.w) * 65535);
    // Same near plane and reversed perspective depth as triangle vertices.
    out[i].rgb.w = .001f * cam.center.w / depth;
    out[i].bin = bin;
    atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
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

kernel void orderGaussians(device const Projected *points [[buffer(0)]],
                           device atomic_uint *bins [[buffer(1)]], device uint *order [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    if (points[i].opacity > 0) {
        uint index = atomic_fetch_add_explicit(bins + points[i].bin, 1u, memory_order_relaxed);
        order[index] = i;
    }
}

struct TriangleVertex {
    float4 position [[position]];
    float3 point;
    float3 color;
};

vertex TriangleVertex studioVertex(uint id [[vertex_id]],
                                   device const packed_float3 *xyz [[buffer(0)]],
                                   device const float4 *rgba [[buffer(1)]],
                                   constant float4x4 &model [[buffer(2)]],
                                   constant Camera &cam [[buffer(3)]],
                                   constant uint &colored [[buffer(4)]]) {
    float3 p = (model * float4(float3(xyz[id]), 1)).xyz - cam.center.xyz;
    if (cam.surface.y > 0) {
        float3 key = keyDirection(cam.sun.xyz);
        p.xy -= (p.z - cam.up.w) * key.xy / key.z;
        p.z = cam.up.w;
    }
    float2 plane = float2(dot(p,cam.right.xyz), dot(p,cam.up.xyz));
    float depth = cam.back.w - dot(p,cam.back.xyz);
    float4 clip = float4(plane * (2 * cam.viewport.z / cam.viewport.xy), .001f * cam.center.w, depth);
    return {clip, p, colored ? rgba[id].rgb : float3(.78f)};
}

fragment float4 studioFragment(TriangleVertex in [[stage_in]], constant Camera &cam [[buffer(0)]]) {
    if (cam.surface.y > 0) return float4(0,0,0,.52f * cam.sun.w);
    if (cam.right.w > 0 && in.point.z < cam.up.w) discard_fragment();
    float3 n = normalize(cross(dfdx(in.point), dfdy(in.point)));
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

struct Raster {
    float4 position [[position]];
    float2 uv;
    float4 color;
};

vertex Raster gaussianVertex(uint vertexID [[vertex_id]], uint instance [[instance_id]],
                             device const Projected *points [[buffer(0)]], device const uint *order [[buffer(1)]]) {
    Projected g = points[order[instance]];
    float2 uv = float2(vertexID & 1, vertexID >> 1) * 6.f - 3.f;
    float2 pos = g.center + uv.x * g.axisX + uv.y * g.axisY;
    return {float4(pos, g.rgb.w, 1), uv, float4(g.rgb.xyz, g.opacity)};
}

vertex Raster shadowVertex(uint vertexID [[vertex_id]], uint instance [[instance_id]],
                           device const ShadowPoint *points [[buffer(0)]]) {
    ShadowPoint g = points[instance];
    float2 uv = float2(vertexID & 1, vertexID >> 1) * 6.f - 3.f;
    float2 pos = g.center + uv.x * g.axisX + uv.y * g.axisY;
    return {float4(pos, g.depth, 1), uv, float4(0, 0, 0, g.opacity)};
}

fragment float4 gaussianFragment(Raster in [[stage_in]]) {
    float r2 = dot(in.uv, in.uv);
    if (r2 > 9) discard_fragment();
    float alpha = min(0.99f, in.color.a * exp(-0.5f * r2));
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
