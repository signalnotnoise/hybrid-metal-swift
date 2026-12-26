# 03 — Build, CI, and Testing

Index: [../knowledge-graph.md](../knowledge-graph.md). Workflow:
[../../.github/workflows/ci.yml](../../.github/workflows/ci.yml). Tests:
[../../Tests/HybridMetalTests/RenderingTests.swift](../../Tests/HybridMetalTests/RenderingTests.swift).

## Local commands

```bash
swift build
swift test
xcodebuild -scheme HybridMetal -destination 'generic/platform=iOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO build
xcodebuild -scheme HybridMetal -destination 'generic/platform=visionOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO build
node scripts/verify-kg.mjs
```

Platforms declared once in [../../Package.swift](../../Package.swift): macOS
15, iOS 18, visionOS 2 (`swift-tools-version: 6.2`, Swift 6 language mode).

Note: `xcodebuild` compiles `Gaussian.metal` at build time and requires the
`MetalToolchain` Xcode component. Command-line `swift test` copies
`Gaussian.metal` into `Bundle.module` and compiles it at runtime.

## CI lanes

`.github/workflows/ci.yml` defines two lanes for pushes to `main` and pull
requests (`permissions: contents: read`, `persist-credentials: false`):

### `hosted` (default, `macos-26`)

Active on every push and PR while `signalnotnoise/hybrid-metal-swift` has no
repo-level Mac Studio runner attached:

1. Selects Xcode 26 (`/Applications/Xcode_26.6.app/Contents/Developer` when
   present) and prints `xcode-select -p`, `xcodebuild -version`, and
   `swift --version`.
2. Ensures the `MetalToolchain` component is installed (downloads it if missing).
3. Runs `node scripts/verify-kg.mjs`.
4. Runs `swift build`.
5. Runs `swift test` and fails if output contains `Test Case .* skipped` or
   `XCTSkip` (a skipped test is not a passing test).
6. Runs `xcodebuild build` for scheme `HybridMetal` against
   `generic/platform=iOS` and `generic/platform=visionOS`.

### `self-hosted` (optional Mac Studio matrix, Camino pattern)

Runs on `[self-hosted, macOS, mac-studio]` under `environment: mac-studio`
with three legs (`macOS`, `iOS`, `visionOS`), gated on:

```yaml
vars.ENABLE_STUDIO_CI == 'true' &&
(github.event_name == 'push' ||
 (github.event_name == 'pull_request' &&
  github.event.pull_request.head.repo.full_name == github.repository &&
  github.actor != 'dependabot[bot]'))
```

Fork PRs, `dependabot[bot]` PRs, and `pull_request_target` never run on the
Studio runner. Configure required-reviewer and branch-policy protection on the
`mac-studio` GitHub Environment (`Settings -> Environments -> mac-studio`)
before setting `ENABLE_STUDIO_CI=true` so unapproved PR code cannot run on the
persistent runner. Each leg isolates SwiftPM output, DerivedData, caches, module
cache, and temp files under `.hybrid-metal-ci/<run_id>-<attempt>-<platform>`
via [.github/scripts/ci-workspace.sh](../../.github/scripts/ci-workspace.sh),
with a per-ref and per-platform concurrency group and `if: always()` cleanup.

## Deterministic test suite (`HybridMetalTests`)

`Tests/HybridMetalTests/RenderingTests.swift` contains twenty-six deterministic
Gaussian/hybrid tests, `Tests/HybridMetalTests/MeshLODTests.swift` adds eight
deterministic mesh-simplification and adaptive-LOD tests, and
`Tests/HybridMetalTests/MeshPBRTests.swift` adds eight deterministic PBR
validation and GPU shading tests (no network, no live ML models, no external
fixtures):

- `testRejectsIncompleteCloud`: asserts `GaussianCloud` rejects SH length
  mismatch for degree 1.
- `testRejectsNonPositiveOrNonFiniteScale`: asserts `GaussianCloud` rejects
  zero, negative, `NaN`, and `+Inf` scale values.
- `testRejectsNonUnitOrNonFiniteQuaternion`: asserts `GaussianCloud` rejects
  zero, unnormalized, `NaN`, and `+Inf` quaternions.
- `testRejectsInvalidIndex`: asserts `TriangleData` rejects an out-of-bounds
  index (`3` with `3` vertices).
- `testRejectsNonPartitioningTransforms`: asserts `frame(transforms:)`
  rejects gaps, out-of-order, overlapping, empty, and out-of-count ranges.
- `testRejectsInvalidTransformValues`: asserts `frame(transforms:)` rejects
  non-finite translations, non-unit/non-finite rotations, and
  non-positive/non-finite scales.
- `testTransformMovesSplatOffCenter`: renders a red splat at the center,
  then with a translation transform, and asserts the center pixel clears.
- `testTwoRangesMoveIndependently`: renders two offset splats and asserts
  moving only range `0..<1` into the center lights the center pixel while
  moving range `1..<2` off-center leaves it clear.
- `testRejectsInvalidFramingBounds` / `testFramingBoundsShiftFraming`:
  `framingBounds` validation and its effect on the framed center.
- `testAnimatedStationaryReuseAndMove`: animated stationary ranges render
  identically across cache-populating and cache-hit frames, then re-project
  when a transform changes.
- `testPersistentViewportTargets` verifies that motion redraws the scene
  using the same color textures, water survives a land round trip, captures
  stay independent, and pause, resize, sky aliasing and cache discard work.
  `testMixedDepthAndOrbit` checks both depth targets during camera motion.
- `testAnimatedGroundShadowCompaction` checks visible and fully culled
  casters, compares land shadow intensity with the static path, then switches
  through water and back. `testMixedDepthAndOrbit` also submits animated
  ground passes for triangle-only and mixed scenes.
- `testAnimatedWaterReflectionRenders`: animated water reflection
  passes (quarter-resolution, second projected buffer) complete without
  command-buffer errors across frames.
- `testAnimatedResumeAfterCaptureReprojects`: a non-optimized inspection
  capture between animated frames invalidates stationary reuse, and the
  resumed animated frame re-projects correctly.
- `testPauseRestoresFullQualityLayers`: a paused (`animated: false`)
  interactive water frame byte-matches a fresh full-quality render, proving
  animated layers are not reused after pausing.
- `testAnimatedLODKepsHighOpacitySmallSplat`: at a 0.72 px projected axis, an
  opacity-1 splat stays visible in animated mode.
- `testAnimatedForegroundPreservesSubpixelCoverage`: renders 24 overlapping
  semi-translucent sub-pixel splats (`opacity = 0.4` / `0.6`, `~0.72 px` axis)
  and asserts animated output matches full-quality static output (verifying
  slot-0 `lod = .zero` prevents Vanguard-style armor erosion).
- `testAnimatedGroundShadowOverdrawSaturationParity`: stacks 218 casters plus
  2 offset soft-edge casters, asserting saturated interior shadow matches
  static within `<= 10/255`, soft edges are preserved, and moving casters away
  clears the ground.
- `testSIMDBinCoalescingMixedBins`: renders 40 interleaved front-red and
  back-blue splats across multiple SIMD groups and two ranges, verifying
  correct depth-sorted occlusion from opposing yaw angles (`0` and `π`).
- `testDepthSortingOutsideFramingRadius`: translates overlapping closer-red
  and farther-blue splats to both `+5` and `-5` (outside `±framingRadius`)
  in static and animated modes, verifying unbounded hyperbolic depth binning
  keeps the closer splat in front.
- `testPrepareMultipleCloudsMatchesConcatenatedCloud`: verifies
  `GaussianRenderer.prepare([cloudA, cloudB])` matches single-cloud
  concatenation in bounds and rendered pixels (static and transformed).
- `testPrepareMultipleCloudsRejectsEmptyAndMismatchedSHDegree`: asserts
  `prepare([])` and mismatched `shDegree` values throw
  `GaussianRenderer.Failure`.
- `testHalfPrecisionSHUploadMatchesDegree3AndClampsExtremeValues`: verifies
  degree-3 `packed_half3` rendering and clamping of finite extreme SH values
  (`±1e10`) without `NaN` or black pixels.
- `testAnimatedOcclusionCompactionPreservesCoverageAndOrder`: stacks 40
  front-red and 40 back-blue splats with offset translucent green edge splats,
  verifying animated occlusion compaction matches full-quality output within
  `<= 1/255` from `yaw = 0` and `yaw = π` and survives `discardViewportCache()`,
  plus a mixed front-bright / slightly-behind-dark dense stack inside slice 0
  verifying zero intra-slice culling race (`maxDiff <= 1/255` across the full
  frame).
- `testMixedDepthAndOrbit`: creates a red Gaussian splat at the origin and a
  triangle at `x = 0.5`, renders into a `129 × 129` `BGRA8Unorm` shared texture
  at `yaw = 0` and `yaw = π` with `skybox: true`, and checks the center pixel
  confirms reversed-Z occlusion from both directions. Skips only when
  `MTLCreateSystemDefaultDevice()` is `nil` (treated as CI failure by the
  zero-skip check).

`Tests/HybridMetalTests/MeshLODTests.swift` covers:

- `testTriangleDataAttributeValidation`: validates optional PBR streams
  (`opacity`, unit `normals`, `.vertex`/`.faceVarying` `uvs`, `materialIDs`,
  `metallic`, `roughness`, `occlusion`, `emissive`) and rejects strict
  `MeshPBR` boundary violations.
- `testSimplifierPreservesValidityWindingBoundariesAndHardEdges`: checks
  non-degenerate indices, consistent winding, open boundary retention, and box
  corners.
- `testSimplifierPreservesColorsNormalsUVSeamsMaterialPartitionsAndPBRChannels`:
  confirms zero attribute synthesis on bare meshes, material partition survival,
  zero UV seam bleed, and Stage A vertex UV/PBR preservation.
- `testTwoStageClusteringAndCascadeMonotonicError`: verifies Stage A clustering
  followed by Stage B cascading produces descending triangle counts and
  monotonically non-decreasing `geometricError`.
- `testSimplifierCancellationAndStaleResultRejection`: confirms task
  cancellation and rejection of stale background builds after
  `discardViewportCache()` or `lodPolicy` changes.
- `testInteractiveLODSelectionHysteresisAndSharedInstancing`: verifies one
  shared GPU LOD chain across 3 instances, independent per-instance selection,
  and zero oscillation inside the `±15%` hysteresis deadband.
- `testOriginalQualityFallbackAndIsolatedCapture`: confirms original fallback
  when disabled and byte-exact `interactive: false` captures without altering
  interactive hysteresis state.
- `testLODCacheMemoryBudgetEviction`: verifies LRU eviction keeps
  `cachedMeshLODBytes <= maxCacheBytes`.

`Tests/HybridMetalTests/MeshPBRTests.swift` covers:

- `testTriangleMaterialAndTextureValidation`: rejects invalid materials,
  missing/out-of-range `materialIDs`, malformed/grayscale PNGs, `.a` on RGB
  PNGs, missing UVs, out-of-range factors/cutoffs/`normalScale`/`emissiveFactor`,
  and PBR vertex colors outside `0...1`; accepts valid RGBA PNGs with `.a`.
- `testLegacyMeshShadingUnchangedByPBRSupport`: verifies `isPBR == false`
  meshes match `studioFragment` directly while PBR meshes decode sRGB→linear.
- `testVertexSRGBLinearMetallicRoughnessEmissionAndAO`: verifies metallic vs
  dielectric response, smooth vs rough GGX specular peaks, linear emission on
  black base color, and AO modulated by `occlusionStrength`.
- `testAlphaModesOpaqueMaskBlendAndNoDoubleOpacity`: verifies `.opaque`,
  `.mask(cutoff:)`, and `.blend` without double opacity across vertex
  `opacity`, `colors.a`, and `opacityMap`.
- `testBlendIntraMeshSolidOverlapAndTranslucentDepthOrdering`: verifies
  two-pass `.blend` depth ordering inside one mesh in both triangle orders
  (solid-over-solid, solid-over-translucent, translucent-over-solid) plus
  depth occlusion of a Gaussian splat behind a solid `.blend` mesh.
- `testIndexedPNGMapsChannelSelectorsAndBottomLeftUVs`: verifies `.vertex` and
  `.faceVarying` bottom-left UV sampling, straight unpremultiplied RGBA8 PNG
  decoding on low-alpha pixels, and packed ORM channel selectors.
- `testTangentSpaceNormalMapping`: verifies tilted `+X/-X/+Y/-Y` tangent-space
  normal maps shift shading in the expected direction and `normalScale = 0`
  matches flat shading.
- `testMultiMaterialFaceSubsetsAndLODCaptureIntegration`: verifies interleaved
  `materialIDs` submesh reordering with `.faceVarying` UVs, `MeshSimplifier`
  forwarding `materials`/`textures`/`isPBR`, exclusion of shared GPU textures
  from `cachedMeshLODBytes`, and full-quality `interactive: false` captures.

## Unverified surfaces

`swift test` and generic `xcodebuild` builds do **not** verify:

- Live `CAMetalDrawable` presentation or display-loop cadence inside a host app.
- Physical iOS or visionOS GPU execution and visual appearance across real
  scenes.
- Interactive cache hit ratios or large-cloud frame-time budgets.

Changes affecting those paths must be tested in a host app (such as `Mesquette`)
on the target device and reported explicitly.
