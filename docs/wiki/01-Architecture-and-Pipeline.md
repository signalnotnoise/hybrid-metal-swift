# 01 — Architecture and Pipeline

Index: [../knowledge-graph.md](../knowledge-graph.md). Source:
[../../Sources/HybridMetal/GaussianRenderer.swift](../../Sources/HybridMetal/GaussianRenderer.swift)
and [../../Sources/HybridMetal/Gaussian.metal](../../Sources/HybridMetal/Gaussian.metal).

## Shader bundling and loading

`Package.swift` processes `Gaussian.metal` as a SwiftPM resource:

- Command-line `swift build` / `swift test` copies `Gaussian.metal` into
  `Bundle.module`; `GaussianRenderer` compiles it at runtime via
  `MTLDevice.makeLibrary(source:options:)`.
- Xcode compiles `.metal` resources into the bundle's default metallib; when no
  `.metal` source URL exists in `Bundle.module`, `GaussianRenderer` falls back
  to `MTLDevice.makeDefaultLibrary(bundle: .module)`.

## Frame encoding stages

Each call to `GaussianRenderer.frame(...)` encodes work onto a single private
`MTLCommandQueue` and returns the uncommitted `MTLCommandBuffer`:

1. **Optional Gaussian compute sort (skipped when renderer has `count == 0`):**
   - Blit-clears the `65,536`-entry `UInt32` `bins` histogram buffer.
   - During interactive animation on ground, grass or sand, the shadow pass
     specializes `projectGaussians` with function constant 0 enabled. It
     writes compact 24-byte `ShadowPoint` records into the secondary buffer,
     reserving consecutive instances per active SIMD group through the
     indirect draw arguments and skipping the histogram, prefix scan and
     sort. An early opacity check rejects invisible casters before reading
     scales/rotations; a private `W × H × 4`-byte `shadowCoverage` buffer
     tracks conservative fixed-point optical depth (`SHADOW_SAT = 1280`) so
     small splats whose entire tight-extent pixel bbox (up to `7×7`) is already
     saturated are culled before emitting `ShadowPoint`s.
     Only alpha contributes to the terrain, so coverage is one minus the
     product of the uncovered fractions.
   - For foreground, water and nonanimated shadow draws, `projectGaussians`
     encodes all `GaussianTransform` ranges in one `.concurrent` compute
     encoder (binding inputs, output, camera, and 4-byte `sortKeys` once per
     batch; one identity dispatch over `0..<count` when `transforms` is
     empty), each with its range base offset and similarity transform
     (`scale * R * local + translation`, composed `wxyz` quaternions,
     SH evaluated with the inverse-rotated view direction) writing 32-byte
     `Projected` records (`half4 colorOpacity`, `half2 axisX`, `half axisY`),
     4-byte `sortKeys` (`bin + 1`, `0` when culled), and SIMD-coalesced
     `bins` histogram counts; then a single serial compute encoder runs
     `scanGaussians` and `orderGaussians` (streaming 4-byte `sortKeys` with
     SIMD-coalesced offset claims).
     Under `interactive && animated`, ranges whose transform and the camera
     are unchanged since the previous frame of the same view skip their
     dispatch and restore their cached bin histogram (their projected data
     and `sortKeys` persist per view; animated water reflection uses
     `projectedSecondary` and `sortKeysSecondary`). Coverage-preserving
     distance LOD applies **only** to the quarter-resolution secondary pass
     (`slot 1`: `0.85 px / opacity < 0.8`); foreground (`slot 0`) always
     uses `lod = .zero` so dense semi-translucent FLiTo armor surfaces keep
     100% coverage during playback. Non-optimized renders invalidate that
     reuse state.
     It transforms each splat into view space, optionally
     projects onto the ground plane for the shadow pass, computes the 2D
     perspective covariance Jacobian and Cholesky ellipse axes (with `+0.3`
     pixel regularization), evaluates degree 0–3 spherical harmonics from the
     `packed_half3` (`Float16`) SH input buffer and
     optional Earth/space directional lighting, feathers Earth waterlines, culls
     behind `0.001 * radius` or below `opacity <= 1/255` or outside
     `±(0.5 * viewport + 3 * sqrt(cov))`, writes reversed-Z center depth
     `0.001 * radius / depth`, assigns one of `65,536` depth bins via the
     unbounded hyperbolic mapping `saturate(cam.back.w / (cam.back.w + depth)) * 65535`
     (so animated splats outside `±framingRadius` never collapse into a single
     bin), and atomically increments `bins[bin]`.
   - `scanGaussians`: one 256-thread group scans 256 bins per lane and writes
     the visible instance count directly into `MTLDrawPrimitivesIndirectArguments`
     (`args = [4, visibleCount, 0, 0]`) with no CPU readback.
   - `orderGaussians`: atomically claims each visible splat's sorted slot in
     `order`.
   - Under `interactive && animated` on the foreground pass (`slot == 0`,
     `count <= 65,536 * 1024`), race-free front-to-back exact-order occlusion
     compaction runs after `orderGaussians`: `occCoverage` (`W × H × 4` B) is
     blit-cleared, `prepareOcclusion` splits sorted indices into `8`
     front-to-back slices, and each slice separates read-only culling from
     accumulation: `cullOccSlice` (for slices `1..<8`) tests each splat with a
     single `uchar` read from the `2×2` saturated-tile pyramid `tileSafe`
     (built strictly from closer slices `0..<s`), `accumOccSlice` (for slices
     `0..<7`) conservatively accumulates optical depth into `occCoverage`
     (`OCC_SAT = 1536`, `exp(-6.0) = 0.00248 < 0.64/255`, factor `0.90`),
     and `buildTileRaw` + `buildTileSafe` refresh the `2×2` raw and `3×3`/`5×5`
     safe tile masks before the next slice. Finally,
     `countAliveBlocks` / `scanAliveBlocks` / `compactAlive` reuse `bins` to
     pack surviving indices into `compactOrder` in exact original back-to-front
     order without touching `sortKeys`.
2. **Scene render pass (`drawScene`):**
   - When `scene` is non-empty, attaches a `.private` `depth32Float`
     attachment cleared to `0` (reversed-Z far plane). Interactive renders reuse
     matching attachment storage per pass. Captures allocate independently.
   - Draws opaque triangles (`studioVertex` / `studioFragment` for legacy
     `isPBR == false` meshes; `pbrOpaque` with `pbrVertex` / `pbrFragment` for
     PBR `.opaque`, `.mask`, and solid `.blend` submeshes) with `writeDepth`
     (`greaterEqual`, writes enabled). Legacy meshes keep buffer `4` flags
     (`bit 0 = hasColors`, `bit 1 = hasNormals`) and buffer `5` normals
     unchanged. PBR submeshes bind `PBRMaterialUniform` (64 B), optional
     `uvs`, packed `half4` `pbrScalars`, `emissive`, `indices` (for
     `.faceVarying` vertex pulling via `drawPrimitives`), and texture slots
     `0...6` (sRGB views for `baseColorMap`/`emissiveMap`, linear views for
     scalar/normal maps; 1×1 white/normal fallbacks when omitted). Fragments
     use Cook-Torrance GGX, height-correlated Smith-GGX, Schlick Fresnel,
     analytic environment IBL (Earth/Space/Studio/non-skybox), Lagarde
     specular AO, cotangent-frame normal mapping using unflipped bottom-left
     UVs (`sign(dot(cross(dp1, dp2), N))`), Khronos PBR Neutral tone mapping,
     and linear→sRGB output. For `.blend` materials, exact per-submesh alpha
     bounds either promote all-solid ranges (`>= 254.5/255`) to single-pass
     opaque (`alphaMode = 0`), keep all-translucent ranges in the blend pass
     (`alphaMode = 2`), or split mixed ranges into mutually exclusive solid
     (`alphaMode = 3`, `writeDepth`) and translucent (`alphaMode = 2`,
     `readDepth`) passes so nearest solid surfaces win independent of triangle
     order. On `interactive: true` frames with `lodPolicy.enabled`, each
     instance selects its shared simplified LOD level from projected
     object-space geometric error with `±hysteresis` deadband;
     `interactive: false` captures always draw original full-resolution
     buffers.
   - When `count > 0`, switches to `readDepth` (`greaterEqual`, writes
     disabled) and renders sorted translucent splats (`gaussianVertex` /
     `gaussianFragment`) as an instanced 4-vertex triangle strip sized to the
     exact 8-bit extent `min(3, sqrt(2 * ln(opacity * 255)))` with
     premultiplied alpha blending clamped to `0.99`.
   - When any PBR submesh has a translucent `.blend` pass (`alphaMode = 2`),
     draws those submeshes after splats with `pbrBlend` and `readDepth`, sorted
     back-to-front by instance view depth, outputting premultiplied linear-shaded
     sRGB color.
   - Animated land shadows use `shadowVertex` to index the compact 24-byte
     `ShadowPoint` buffer directly with the same tight quad extent and write
     only alpha through `gaussianFragment`.
   - Fragments beyond `r² > 9` or with final `alpha < 1 / 255` are discarded.
3. **Optional `skybox` composite pass (`skybox == true`):**
   - Renders the foreground into a full-resolution transparent offscreen texture
     (`city`).
   - For Earth water or lit Earth ground/sand/grass, renders a half-resolution
     offscreen texture (`reflection`): mirrored across `waterZ` for `.water`, or
     ground-sheared shadow pass (`camera[6].y = 1`) for shadows.
   - Draws a fullscreen triangle (`duskVertex` / `duskSky`) that reconstructs
     the Z-up world ray and composites `city` over the selected backdrop:
     - `0` (`.earth`): dynamic day/twilight/night sky, sun/moon discs, clouds,
       shadowed terrain (`ground`, `sand`, `grass`), or rippled water with
       distorted `reflection` sampling and foreground grading.
     - `1` (`.space`): spherical noise nebula band, two star layers, key star,
       and optional occluding lit planet.
     - `2` (`.studio`): neutral radial gradient.
     - `3` (`.void`): flat black.

When `skybox` is `false`, step 2 renders straight into the caller's target
texture using `background` as the clear color.
