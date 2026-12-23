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
     specializes `projectGaussians` with function constant 0 enabled. Each
     active SIMD group reserves consecutive records in the secondary buffer
     by incrementing the indirect instance count. The pass keeps the same
     ellipse, opacity falloff, depth test and distance thresholds. It skips
     the histogram, prefix scan and sort. Only alpha contributes to the
     terrain, so coverage is one minus the product of the uncovered fractions.
     Blending in a different order can change rounding in the 8-bit target.
   - For foreground, water and nonanimated shadow draws, `projectGaussians` is dispatched once per `GaussianTransform` range
     (one identity dispatch over `0..<count` when `transforms` is empty),
     each with its range base offset and similarity transform
     (`scale * R * local + translation`, composed `wxyz` quaternions,
     SH evaluated with the inverse-rotated view direction) writing into the
     shared `bins` histogram and its own slice of `projected`; then a single
     `scanGaussians`/`orderGaussians` pair sorts all ranges together.
     Under `interactive && animated`, ranges whose transform and the camera
     are unchanged since the previous frame of the same view skip their
     dispatch and restore their cached bin histogram (their projected data
     persists per view; the reflection view uses a second projected
     buffer), and coverage-preserving distance LOD culls only splats below
     both a projected-size threshold and an opacity floor: main view
     0.80 px / 0.75, quarter-resolution reflection/shadow view 0.85 px / 0.8
     (high-contribution splats are always kept; a 1 px main-view cutoff
     visibly holed dense FLiTo surfaces). Non-optimized renders invalidate
     that reuse state.
     It transforms each splat into view space, optionally
     projects onto the ground plane for the shadow pass, computes the 2D
     perspective covariance Jacobian and Cholesky ellipse axes (with `+0.3`
     pixel regularization), evaluates degree 0–3 spherical harmonics and
     optional Earth/space directional lighting, feathers Earth waterlines, culls
     behind `0.001 * radius` or below `opacity <= 1/255` or outside
     `±(0.5 * viewport + 3 * sqrt(cov))`, writes reversed-Z center depth
     `0.001 * radius / depth`, assigns one of `65,536` depth bins, and
     atomically increments `bins[bin]`.
   - `scanGaussians`: one 256-thread group scans 256 bins per lane and writes
     the visible instance count directly into `MTLDrawPrimitivesIndirectArguments`
     (`args = [4, visibleCount, 0, 0]`) with no CPU readback.
   - `orderGaussians`: atomically claims each visible splat's sorted slot in
     `order`.
2. **Scene render pass (`drawScene`):**
   - When `scene` is non-empty, allocates a transient `.private` `depth32Float`
     attachment cleared to `0` (reversed-Z far plane).
   - Draws opaque triangles (`studioVertex` / `studioFragment`) with
     `writeDepth` (`greaterEqual`, writes enabled). Normals come from
     `dfdx`/`dfdy` cross products oriented toward the eye; fragments below the
     active Earth waterline are discarded.
   - When `count > 0`, switches to `readDepth` (`greaterEqual`, writes
     disabled) and renders sorted translucent splats (`gaussianVertex` /
     `gaussianFragment`) as an instanced 4-vertex triangle strip spanning
     `[-3, 3]` with premultiplied alpha blending clamped to `0.99`.
   - Animated land shadows use `shadowVertex` to index the compact buffer
     directly and write only alpha through the same Gaussian fragment shader.
   - Fragments beyond `r² > 9` are discarded.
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
