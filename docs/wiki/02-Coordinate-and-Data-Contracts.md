# 02 — Coordinate and Data Contracts

Index: [../knowledge-graph.md](../knowledge-graph.md). Types:
[GaussianCloud.swift](../../Sources/HybridMetal/GaussianCloud.swift),
[TriangleGeometry.swift](../../Sources/HybridMetal/TriangleGeometry.swift),
[TriangleData.swift](../../Sources/HybridMetal/TriangleData.swift),
[TriangleMaterial.swift](../../Sources/HybridMetal/TriangleMaterial.swift),
[Surface.swift](../../Sources/HybridMetal/Surface.swift),
[GaussianEnvironment.swift](../../Sources/HybridMetal/GaussianEnvironment.swift),
[GaussianTransform.swift](../../Sources/HybridMetal/GaussianTransform.swift).

## Camera and coordinate frame

- **Up axis:** `+Z` up.
- **Initial view:** camera starts on `+X` (`yaw = 0`, `pitch = 0`), looking at
  the center of `GaussianRenderer.bounds(scene)`.
- **Orbit basis:**
  - `right = (-sin(yaw), cos(yaw), 0)`
  - `back = (cos(yaw) * cos(pitch), sin(yaw) * cos(pitch), sin(pitch))`
  - `up = cross(back, right)`
- **Angles and zoom:** `yaw` and `pitch` are radians. `zoom` must be finite and
  strictly positive; camera distance is `radius * 2.6 / zoom`, with
  `radius = max(length(maximum - minimum) * 0.5, 0.01)` and focal scale
  `min(width, height) * 1.1`.
- **Depth convention:** reversed-Z (`greaterEqual` compare). Near plane depth is
  `0.001 * radius / depth` for both triangles and splats.
- **Known trade-off:** splats depth-test against opaque triangles using each
  splat's center depth, so very large splats can show approximate intersections.
- **Waterline:** only applied when `skybox == true`, `settings.world == .earth`,
  and `surface == .water`. `waterScale = min(radius, max.z - min.z)` and
  `waterZ = min.z - center.z + waterScale * waterLevel`.

## `GaussianCloud` binary layout

All arrays are tightly packed `Float` values indexed by splat `0..<count`:

| Array | Length | Convention |
| --- | --- | --- |
| `xyz` | `count * 3` | World-space center positions (`x, y, z`) |
| `scaling` | `count * 3` | Positive linear axis scales (`sx, sy, sz`) |
| `quaternion` | `count * 4` | Unit rotation quaternions in `w, x, y, z` order |
| `opacity` | `count` | Linear opacity (`1 <= count <= Int(UInt32.max)`) |
| `rgbSH` | `count * 3 * (shDegree + 1)²` | Real SH RGB triples in 3DGS PLY basis order, degrees `0...3` |

`GaussianCloud.init` validates both array lengths and numeric invariants
before storing attributes:

- All values in `xyz`, `scaling`, `quaternion`, `opacity`, and `rgbSH` must be
  finite (no `NaN` or `±Inf`).
- `scaling` values must be strictly positive (`> 0`).
- `opacity` values must be non-negative (`>= 0`).
- Each `wxyz` quaternion must be unit-length within `|‖q‖² - 1| <= 1e-2`
  (accommodating `Float16`/`BFloat16`-converted outputs).

`GaussianRenderer.prepare(_:)` accepts either one `GaussianCloud` or an array
`[GaussianCloud]` (all sharing the same `shDegree`, uploaded directly into
contiguous GPU slices without host-side concatenation). During upload, `rgbSH`
is converted in `1 << 20`-float chunks to `Float16` (`packed_half3`, clamped
to `[-65504, 65504]`), halving GPU SH memory and bandwidth while keeping
`GaussianCloud`'s host API in `Float32`. It also verifies
`UInt64(totalCount) * UInt64((shDegree + 1)²) <= UInt64(UInt32.max)` and that
every input buffer fits within `MTLDevice.maxBufferLength`.

## `GaussianTransform` range transforms

`frame(..., transforms:)` (default `[]`, static cloud) applies one
similarity transform per contiguous splat range on the GPU:
`world = scale * R(rotation) * local + translation`, with `rotation` a unit
`wxyz` quaternion and `scale` a strictly positive uniform factor.
Non-uniform scale is unsupported because it cannot be represented in the
quaternion/scale splat parameterization. When the list is non-empty, ranges
must partition `0..<count` in order (no gaps, overlaps, or empty ranges) and
every value must be finite, otherwise `frame` throws
`GaussianRenderer.Failure` before encoding. Projection uses one dispatch
per range into a shared depth-bin histogram with one global scan/sort/draw,
so ranges interleave correctly in depth. SH coefficients stay in
splat-local space: the shader evaluates them with the view direction rotated
by the inverse entity rotation. Camera framing, `bounds(_:)`, and the water
plane always use the untransformed cloud, so animated ranges must stay
inside the framing sized for their motion volume. `framingBounds:` may
supply that framing explicitly as the world bounds of base placements
(excluding animation); it must be finite with `minimum <= maximum`
componentwise, otherwise `frame` throws `Failure`.

## `TriangleData` and `TriangleGeometry`

`TriangleData` expects unpadded native little-endian buffers (never padded
`SIMD3` arrays):

| Buffer | Stride | Validation |
| --- | --- | --- |
| `positions` | `12` bytes/vertex (`Float32` XYZ) | Non-empty, multiple of `12`, `<= UInt32.max` vertices, all finite |
| `indices` | `12` bytes/triangle (`UInt32` × 3) | Non-empty, multiple of `12`, every index `< vertexCount` |
| `colors` | `16` bytes/vertex (`Float32` RGBA, optional) | `nil` (neutral gray `0.78`) or exact length `vertexCount * 16`, finite (sRGB RGB + linear alpha when paired with `MLX3DRuntime.MeshPBR`) |
| `opacity` | `4` bytes/vertex (linear `Float32`, optional) | `nil` or `vertexCount * 4`, finite in `0...1`; independent of `colors` |
| `normals` | `12` bytes/vertex (`Float32` unit XYZ, optional) | `nil` or `vertexCount * 12`, finite, components in `-1...1`, strict `\|‖n‖² - 1\| < 1e-2` |
| `uvs` | `.vertex`: `8` B/v; `.faceVarying`: `24` B/tri (optional) | `nil` or exact length, finite bottom-left `Float32` UV pairs |
| `materialIDs` | `4` bytes/triangle (`UInt32`, optional) | `nil` or `triangleCount * 4`, each `<= Int32.max` |
| `metallic`, `roughness`, `occlusion` | `4` bytes/vertex (linear `Float32`, optional) | `nil` or `vertexCount * 4`, finite in `0...1` |
| `emissive` | `12` bytes/vertex (linear `Float32` RGB, optional) | `nil` or `vertexCount * 12`, finite and `>= 0` |
| `materials` | `[TriangleMaterial]?` (optional) | `nil` or non-empty; requires `materialIDs` (all `< materials.count`) when `count > 1`; factors/cutoff/`occlusionStrength` in `0...1`, `normalScale >= 0` with finite `2 * normalScale`, `emissiveFactor >= 0` |
| `textures` | `[Data]` (default `[]`) | Encoded PNGs `> 25` B, PNG signature, single complete `CGImageSource` image, color type byte 25 equal to `2` (RGB) or `6` (RGBA); any map requires `uvs != nil` and valid index; `.a` channel selector requires RGBA (`6`) |

When `isPBR` is `true` (`materials != nil || !textures.isEmpty || opacity != nil || metallic != nil || roughness != nil || occlusion != nil || emissive != nil`), `colors` must also stay in `0...1` and its RGB channels are decoded sRGB→linear while alpha stays linear. Opacity precedence is `opacityMap > vertex opacity > vertex colors.a > opacityFactor > 1.0` (never multiplied together; `.opaque` forces `1.0`). Omitted (`nil`) optional attributes remain `nil` through `MeshSimplifier` decimation and LOD chain generation; `MeshSimplifier` forwards `materials` and `textures` without synthesizing missing channels.

`TriangleMaterial` mirrors `MLX3DRuntime.PBRMaterial` with nested `AlphaMode` (`.opaque`, `.mask(cutoff:)`, `.blend`) and `Channel(_ texture: Int, _ component: Component = .r)` (`r/g/b/a`; packed ORM uses R=occlusion, G=roughness, B=metallic). `baseColorMap` and `emissiveMap` are sRGB; scalar and normal maps are linear. UVs use bottom-left origin and `repeat` wrap (`st = (u, 1 - v)` for Metal sampling; unflipped `(u, v)` for cotangent-frame normal mapping).

`TriangleGeometry` is class-bound (`AnyObject`) so `GaussianRenderer` caches
uploaded GPU buffers and shared simplified LOD chains by
`ObjectIdentifier(self)`. Replace the object identity when modifying geometry
bytes; transform-only updates (`Mesh.model`) perform no reupload.

## `Surface` <-> `Gaussian.metal` ABI

| Swift case | `rawValue` | Metal `SurfaceID` | Behavior on Earth (`skybox: true`) |
| --- | --- | --- | --- |
| `.sky` | `0` | `SkyOnly` | Backdrop only; no ground/water plane |
| `.water` | `1` | `Water` | Animated ripples + half-res mirrored reflection |
| `.ground` | `2` | `Ground` | Stone/ground plane + half-res projected shadows |
| `.sand` | `3` | `Sand` | Sand plane + half-res projected shadows |
| `.grass` | `4` | `Grass` | Grass plane + half-res projected shadows |

Non-Earth worlds override `surface` to `.sky`. Reordering or renumbering
`Surface` without updating `enum SurfaceID` in `Gaussian.metal` is a breaking
shader ABI bug.

For animated land shadows, Metal function constant 0 selects a 24-byte
`ShadowPoint` in buffer 5 (`float2 center`, `half4 axesOpacity`, `float depth`,
padding). Buffer 6 holds the indirect draw arguments. The main scan sets the
four vertices and zero start offsets. Before projecting shadows the renderer
clears only the instance count at bytes 4–7 and the private `shadowCoverage`
buffer. Color passes keep their 32-byte `Projected` records and histogram in
the same binding slots, with 4-byte `sortKeys` in buffer 10.

## Render target contract

`GaussianRenderer.frame(...)` requires a 2D `MTLTexture` with pixel format
`.bgra8Unorm` owned by `renderer.device`, and finite `zoom > 0`. Violations
throw `GaussianRenderer.Failure`.
