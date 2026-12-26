# HybridMetal — Plan & Decision Log

- **Status:** `0.1.0` (M0) released at commit `229b0db` on
  `https://github.com/signalnotnoise/hybrid-metal-swift` (public, MIT).
  House repo setup, single-type file layout, public API documentation,
  bidirectional knowledge graph, and GitHub-hosted macOS/iOS/visionOS CI are
  completed on branch `chore/house-repo-setup` for review.
- **One-liner:** Dependency-free Metal renderer combining opaque triangle
  meshes and translucent 3D Gaussian splats behind one shared Z-up orbit camera
  and reversed-Z depth buffer.

## 1. Purpose and context

`signalnotnoise` 3D packages (`shap-e-mlx-swift`, `triposr-mlx-swift`,
`flito-mlx-swift`, `mlx-3d-runtime-swift`) produce triangle meshes and 3D
Gaussian splats, and host apps such as `Mesquette` need to preview both
representations together with consistent occlusion, environment lighting,
shadows, and water reflections. `HybridMetal` isolates that Metal rendering
layer in a standalone, zero-dependency Swift package so apps consume it via
SwiftPM (`from: "0.1.0"`).

## 2. Product definition

### Is

- A single SwiftPM library product (`HybridMetal`) using Apple frameworks only
  (`Foundation`, `Metal`, `simd`, `Accelerate`, `ImageIO`) with `Gaussian.metal`
  bundled as a resource.
- A shared Z-up orbit renderer supporting opaque indexed triangles (optional
  RGBA vertex colors), degree 0–3 spherical-harmonic Gaussian splats,
  reversed-Z depth testing, skybox presets (`earth`, `space`, `studio`,
  `void`), half-resolution ground shadows, and animated water reflections.
- A pure package compatible with macOS 15, iOS 18, and visionOS 2 (declared once
  in [../Package.swift](../Package.swift)).

### Is not (non-goals fence)

- **Not an asset parser or exporter:** no PLY, OBJ, USDZ, or safetensors I/O.
- **Not an ML inference runtime:** model loading and generation belong to the
  `*-mlx-swift` packages.
- **Not a UI shell or display-loop owner:** no SwiftUI views, windowing, or
  `MTKView`/`CAMetalLayer`/Compositor Services lifecycle. Callers own the
  drawable loop and commit returned `MTLCommandBuffer`s in order.
- **Not per-fragment OIT:** splats sort into 65,536 depth bins by center depth
  and depth-test against opaque triangles without writing depth; very large
  splats can show approximate intersections.
- **Local in-memory only:** zero network calls, zero disk writes, zero
  telemetry, zero credentials, and zero background daemons.

## 3. Architecture and target graph

```text
HybridMetal (library, Apple frameworks only, bundles Gaussian.metal)
  <- HybridMetalTests (XCTest target)
```

- Single library target named identically to its product (`HybridMetal`).
- No third-party dependencies, no local sibling-repo dependencies, no
  `systemLibrary` targets, and no `Package.resolved` (SwiftPM generates none
  for a dependency-free package).
- No `.xcodeproj` or app target in this repository; `*.xcodeproj` is ignored in
  `.gitignore`.
- `Gaussian.metal` ships via `.process("Gaussian.metal")` and is loaded from
  source on command-line SwiftPM or from the compiled default metallib under
  Xcode.

## 4. Public contracts and invariants

- **Camera and depth:** Z-up world coordinates, orbit camera starting on `+X`
  rotating around `+Z` (radians), reversed-Z depth (`greaterEqual`, near plane
  `0.001 * radius / depth`).
- **Gaussian input:** `GaussianCloud` requires non-empty `count <= UInt32.max`,
  `shDegree` in `0...3`, matching array lengths, finite values across all
  arrays, strictly positive `scaling`, non-negative `opacity`, unit `wxyz`
  quaternions (`|‖q‖² - 1| <= 1e-2`), and `3 * (shDegree + 1)²` RGB SH floats
  per splat. `GaussianRenderer.prepare(_:)` accepts either a single
  `GaussianCloud` or `[GaussianCloud]` (zero-concatenation direct upload into
  contiguous GPU slices sharing one `shDegree`), packs GPU `rgbSH` as `Float16`
  (`packed_half3`, clamped to `±65504`), and enforces
  `count * (shDegree + 1)² <= UInt32.max` and `MTLDevice.maxBufferLength`.
- **Depth binning:** `projectGaussians` maps positive view depth monotonically
  via `saturate(cam.back.w / (cam.back.w + depth)) * 65535` so animated splats
  moving outside `±framingRadius` never clamp into a single bin.
- **Splat range transforms:** `frame(..., transforms:)` accepts
  `[GaussianTransform]` (default empty = static cloud). Each transform is a
  similarity transform `scale * R * local + translation` with a unit `wxyz`
  quaternion and strictly positive uniform scale (non-uniform scale is not
  representable in the quaternion/scale splat parameterization). When
  non-empty, ranges must partition `0..<count` in order with no gaps,
  overlaps, or empty ranges and all values must be finite, otherwise
  `frame` throws `Failure` before encoding. Projection runs one dispatch per
  range into a shared depth-bin histogram followed by one global
  scan/sort/draw, so independently transformed ranges interleave correctly
  in depth. SH colors are evaluated with the view direction rotated by the
  inverse entity rotation (coefficients stay in splat-local space). Camera
  framing, scene bounds, and the water plane use the untransformed cloud and
  never change with transforms. Optional `framingBounds` overrides the
  framing bounds (validated finite, `minimum <= maximum`); `animated: true`
  together with `interactive: true` enables animated-playback optimizations
  (stationary-range projection reuse, quarter-resolution reflection/shadow
  layers with compact 24 B `ShadowPoint` records and per-pixel optical-depth
  saturation culling on land shadows, and coverage-preserving splat LOD **on
  the secondary slot 1 only** at 0.85 px / opacity < 0.80). Foreground
  (`slot 0`) always uses `lod = .zero` so dense semi-translucent FLiTo armor
  surfaces never erode or flicker during playback; captures and static frames
  keep full quality everywhere. Foreground color and water still use global
  depth sorting. No camera or quality setting changes are required.
- **Triangle input:** `TriangleData` requires packed little-endian `Float32`
  XYZ (`12` B/vertex, finite), `UInt32` indices (`12` B/triangle, every index
  `< vertexCount`), and optional `colors` (`16` B/vertex RGBA; sRGB RGB +
  linear alpha when paired with `MLX3DRuntime.MeshPBR`), independent linear
  `opacity` (`4` B/vertex in `0...1`), unit `normals` (`12` B/vertex,
  components in `-1...1`, strict `|‖n‖² - 1| < 1e-2`), bottom-left `uvs`
  (`.vertex` `8` B/vertex or `.faceVarying` `24` B/triangle), `materialIDs`
  (`4` B/triangle `<= Int32.max`), linear `metallic`/`roughness`/`occlusion`
  (`4` B/vertex in `0...1`), linear non-negative `emissive` (`12`
  B/vertex), optional `materials: [TriangleMaterial]?` (non-empty when set;
  `materialIDs` required when `materials.count > 1`), and optional encoded
  RGB/RGBA PNG `textures: [Data]`. Omitted (`nil`) channels stay `nil` through
  simplification; `MeshSimplifier` forwards `materials` and `textures`.
- **PBR shading & two-pass `.blend`:** `TriangleData.isPBR` routes meshes
  through `pbrVertex`/`pbrFragment` (Cook-Torrance GGX, height-correlated
  Smith-GGX, Schlick Fresnel, analytic environment IBL, Lagarde specular AO,
  Khronos PBR Neutral tone map, linear→sRGB output), matching
  `MLX3DRuntime.MeshPBR` validation, color spaces, channel selectors,
  bottom-left UVs, tangent-space normal maps, and alpha precedence (no double
  opacity). Legacy meshes (`isPBR == false`) remain unchanged on
  `studioVertex`/`studioFragment`. For `.blend` materials (including TRELLIS.2
  meshes tagged `.blend` on solid surfaces), exact opacity bounds promote
  all-solid regions to a single opaque pass, all-translucent regions to a
  depth-read pass, and mixed regions to a mutually exclusive two-pass split
  (solid `alpha >= 254.5/255` writes depth before splats; translucent
  `0 < alpha < 254.5/255` composites after splats with depth-read).
- **Mesh simplification and adaptive LOD:** `MeshSimplifier` simplifies
  immutable `TriangleData` off `@MainActor` (`@concurrent`) via Stage A
  seam/boundary-aware QEM spatial clustering (above `clusteringThreshold`,
  default `600_000`) and Stage B link-checked fold-safe edge-collapse QEM,
  cascading monotonically non-decreasing `geometricError` across levels.
  `GaussianRenderer.lodPolicy` (`MeshLODPolicy`, default targets
  `[2_000_000, 500_000, 100_000, 25_000]`, `1.5 px` error, `15%` hysteresis,
  `512 MiB` LOD cache budget) schedules background LOD builds and selects per
  instance on `interactive: true` only; `interactive: false` captures always
  render immutable full-resolution original geometry without touching LOD
  cache or hysteresis state.
- **Shader ABI:** `Surface.rawValue` (`0...4`) matches `enum SurfaceID` in
  `Sources/HybridMetal/Gaussian.metal`.
- **Render target & queue:** `BGRA8Unorm` 2D texture on `renderer.device`;
  returned `MTLCommandBuffer`s must be committed in order because private
  scratch buffers and tracked interactive render targets are shared on one
  queue. Reuse matching color and depth allocations independently of whether
  their contents need redrawing. Allocate separate targets for captures.
- **Concurrency:** Swift 6 language mode; `@concurrent` `prepare(_:)` /
  `empty()` return `sending GaussianRenderer`; mutable caches and `frame(...)`
  run on `@MainActor`.

## 5. Milestones

| Milestone | Scope | State |
| --- | --- | --- |
| M0 (`0.1.0`) | Core `HybridMetal` renderer, `Gaussian.metal` shader bundle, packed input types, deterministic input validation and offscreen depth/orbit test | Complete (`229b0db`) |
| M0 setup pass | Manifest architecture header, pure-package `.gitignore`, one-primary-type-per-file split of `Scene.swift`, full public doc comments, `AGENTS.md`/`CLAUDE.md`/`docs/*` graph + verifier, hosted `macos-26` CI for macOS/iOS/visionOS | In review (`chore/house-repo-setup`) |
| Animation v1 + shadow/compute tuning + Phase 2 depth/memory fixes + occlusion compaction (unreleased, local) | `GaussianTransform` per-range GPU similarity transforms, static framing/water, transforms in cache key, persistent interactive viewport color/depth targets, `slot 0` `lod = .zero` foreground fix (`Profile-36432`), 32 B `Projected` + 24 B `ShadowPoint` + 4 B `sortKeys`, SIMD-group bin coalescing, concurrent multi-range compute encoder, per-pixel `shadowCoverage` saturation culling (tight `7×7` bbox, `SHADOW_SAT = 1280`), race-free front-to-back exact-order foreground occlusion compaction (`OCC_SAT = 1536`, `K = 8` slices, `cullOccSlice` + `accumOccSlice` + `2×2` `tileRaw`/`tileSafe` pyramid), exact-8-bit quad extent, unbounded hyperbolic depth binning (`Profile-42667`), `GaussianRenderer.prepare(_ clouds:)`, and `Float16` (`packed_half3`) GPU `rgbSH` | Implemented locally, not pushed/released |
| Mesh simplification & adaptive LOD (unreleased, local) | Extended `TriangleData` with optional `MeshPBR`-aligned streams (`opacity`, unit `normals`, `.vertex`/`.faceVarying` `uvs`, `materialIDs`, `metallic`, `roughness`, `occlusion`, `emissive`), added `MeshLODPolicy` and two-stage `@concurrent` `MeshSimplifier` (QEM spatial clustering + link-checked edge-collapse QEM), optional vertex normals in `studioVertex`/`studioFragment`, per-instance screen-error LOD selection with hysteresis, LRU `maxCacheBytes` eviction, `onMeshLODReady`, `prebuildLOD(for:)`, `setLODChain(_:for:)`, and `MeshLODTests` | Implemented locally, not pushed/released |
| Metallic-roughness PBR shading (unreleased, local) | Added `TriangleMaterial`, extended `TriangleData` (`materials`, `textures`, `isPBR`, `validatePBR()`-aligned validation), straight unpremultiplied RGBA8 PNG decoding + mipmaps + shared `MeshEntry.textures`, `pbrVertex`/`pbrFragment` (GGX + analytic IBL + Khronos PBR Neutral + cotangent-frame normal mapping), multi-material submesh reordering (lockstep `.faceVarying` UVs), two-pass `.blend` solid-region depth ordering with all-solid/all-translucent fast paths, and `MeshPBRTests` | Implemented locally, not pushed/released |
| Future milestones | Deferred until measured host-app requirements justify new features (no speculative abstractions or test expansion) | Open |

## 6. Verification and test boundaries

- Covered by `swift test` and CI:
  - Validation rejection for incomplete `GaussianCloud` SH length,
    non-positive/non-finite `scaling`, non-unit/non-finite `quaternion`, and
    out-of-bounds `TriangleData` indices.
  - Offscreen Metal render from opposing yaw angles (`0` and `π`) verifying
    reversed-Z occlusion between a triangle mesh and a Gaussian splat.
  - `GaussianTransform` rejection for non-partitioning ranges and invalid
    translation/rotation/scale values, plus offscreen renders proving a
    translated splat leaves the center pixel and two ranges move
    independently.
  - Animated coverage regression (`testAnimatedForegroundPreservesSubpixelCoverage`),
    shadow overdraw saturation parity (`testAnimatedGroundShadowOverdrawSaturationParity`),
    SIMD bin coalescing (`testSIMDBinCoalescingMixedBins`),
    depth sorting outside `±framingRadius` (`testDepthSortingOutsideFramingRadius`),
    multi-cloud upload parity and validation (`testPrepareMultipleCloudsMatchesConcatenatedCloud`,
    `testPrepareMultipleCloudsRejectsEmptyAndMismatchedSHDegree`), `Float16`
    SH degree-3/clamping checks (`testHalfPrecisionSHUploadMatchesDegree3AndClampsExtremeValues`),
    and animated occlusion compaction parity (`testAnimatedOcclusionCompactionPreservesCoverageAndOrder`).
  - Zero skipped tests in CI (both lanes fail on `XCTSkip` or skipped cases).
- Covered by CI `xcodebuild` legs (hosted `macos-26`, plus optional
  `self-hosted` Mac Studio matrix when `ENABLE_STUDIO_CI == 'true'`):
  - Compilation of `HybridMetal` and `Gaussian.metal` for
    `generic/platform=iOS` and `generic/platform=visionOS`.
- **Not covered by `swift test` or generic builds:**
  - Live `CAMetalDrawable` display-loop presentation and frame pacing.
  - Physical iOS and visionOS GPU shader execution and visual inspection.
  - High-splat-count performance benchmarks.

## 7. Decision log

| ID | Date | Decision | Rationale |
| --- | --- | --- | --- |
| D1 | 2026-12-22 | Keep repo slug `hybrid-metal-swift`, package & product `HybridMetal`, test target `HybridMetalTests`, and 100% `0.1.0` public API compatibility. | Already tagged `0.1.0` and linked by `Mesquette.xcodeproj`; splitting `Scene.swift` into five files preserves module-level source compatibility. |
| D2 | 2026-12-22 | Public repository under `signalnotnoise` with MIT license. | Matches sibling personal 3D/Metal Swift packages (`shap-e-mlx-swift`, `triposr-mlx-swift`, `flito-mlx-swift`, `mlx-3d-runtime-swift`). |
| D3 | 2026-12-22 | Platform floors `.macOS(.v15)`, `.iOS(.v18)`, `.visionOS(.v2)` declared once in `Package.swift`; `swift-tools-version: 6.2` with default Swift 6 language mode. | Supports Apple Silicon Metal and `Mesquette` targets while enabling `@concurrent` + `sending GaussianRenderer` without `@unchecked Sendable`. |
| D4 | 2026-12-22 | Single library target `HybridMetal` (zero third-party deps) `<-` `HybridMetalTests`; no `Package.resolved`, no `.xcodeproj`, no app target. | Pure rendering library; host apps own drawables, UI, and asset I/O. |
| D5 | 2026-12-22 | Dual-lane CI in `.github/workflows/ci.yml`: default GitHub-hosted `macos-26` lane plus Camino-style `[self-hosted, macOS, mac-studio]` matrix isolated via `.github/scripts/ci-workspace.sh` under `.hybrid-metal-ci/` and gated on `vars.ENABLE_STUDIO_CI == 'true'`, the `mac-studio` GitHub Environment, and same-repo events excluding `dependabot[bot]`. | Public repo with zero repo-level Studio runners attached (the Studio runner is registered on `Outward-Labs-LLC`, not `signalnotnoise`). Keeps PRs green on `macos-26` immediately while protecting the persistent runner behind required-reviewer approval once enabled. |
| D6 | 2026-12-22 | Animate splat entities via `GaussianTransform` per contiguous range applied in `projectGaussians` (one dispatch per range, shared histogram, one global scan/sort/draw), similarity transforms only, SH evaluated in splat-local space, static framing/water, transforms in the interactive layer cache key. Timeline sampling, playback clock, and MCP validation stay in the host app; no timeline types and no MLX dependency in HybridMetal. Static-projection cache reuse is a benchmark-first v2 candidate only. | Agreed with the Mesquette MCP Scene Control thread for the 4-aircraft + stationary-city scene (2,142,774 splats packed as contiguous ranges): avoids per-frame `GaussianCloud` rebuilds and per-splat ID buffers while preserving correct global depth interleaving. MLX lazy evaluation cannot rescue stale rasterized layer pixels and adds scheduling cost for O(entities) host-side math. |
| D7 | 2026-12-24 | Disable slot-0 foreground LOD (`lod = .zero`), keeping `0.85 / 0.8` only on quarter-res slot 1; optimize GPU bandwidth and shadow overdraw via 32 B `Projected`, 24 B `ShadowPoint`, 4 B `sortKeys`, SIMD-group bin coalescing, single concurrent projection encoder, serial `scan`/`sort` encoder, per-pixel `shadowCoverage` saturation culling, and exact-8-bit quad extent. | `Profile-36432` (7.73M Vanguard splats, 20 parts, `2056×2516`) traced wing/body holes to slot-0 `0.80 / 0.75` culling and ground slowness (`22.66` vs `55.46` FPS sky) to shadow fragment overdraw (`18.73 ms` in `Render Command 5`). Synthetic Release A/B showed `brightArmor` delta `-79 -> 0` and shadow delta `+41.54 -> +10.89 ms` (`-150 MB` GPU alloc). Live `Profile-42667` Debug trace confirmed `projectShadow` dropped `7.27 -> 1.23 ms` and shadow render `21.25 -> 14.24 ms`, while full-res color `Render Command 3` jumped `10.21 -> 39.95 ms` (`ground`) and `14.45 -> 31.72 ms` (`sky`) with slot-0 LOD disabled. |
| D8 | 2026-12-24 | Replace radius-clamped linear depth bins with unbounded hyperbolic binning `saturate(cam.back.w / (cam.back.w + depth)) * 65535`; add `GaussianRenderer.prepare(_ clouds: [GaussianCloud])` for zero-concatenation direct slice upload; store GPU `rgbSH` as `Float16` (`packed_half3`, clamped to `±65504`). | Live `Profile-42667` (Vanguard walk, `travel.x ∈ [-4.44, +4.44]`, `framingBounds` radius `2.288`) clamped all 7.73M splats into one bin for 48.4% of keyframes (`Chest` over `Head`, `Thigh` over `Skirt`, and `Compute 2` contention up to `10.52 ms` median / `18.82 ms` p95). Live memory profiling peaked at `15.1 GiB` from `O(N²)` CPU array concatenation (`5.56 GB` `Malloc Large (empty)`) and `1,433.6 MiB` Float32 GPU `rgbSH`. Live `Profile-48957` verified `9.05 GiB` peak (`−40%`), `17.9 MB` `Malloc Large (empty)` (`−99.7%`), `1,044 MiB` `IOAccelerator` (`−706 MiB`), `4,214 MiB` playing footprint, and clean sorting across `travel.x = ±4.44`. |
| D9 | 2026-12-24 | Add race-free front-to-back exact-order screen-space occlusion compaction (`prepareOcclusion`, `K = 8` separated `cullOccSlice` + `accumOccSlice` passes backed by a `2×2` `buildTileRaw` + `buildTileSafe` saturation pyramid, `countAliveBlocks`, `scanAliveBlocks`, `compactAlive`, `OCC_SAT = 1536`) for animated foreground (`slot 0`) and tighten `compactShadow` to `SHADOW_SAT = 1280` with up to `7×7` tight-extent bbox saturation culling. | Live `Profile-42667` Instruments trace + user screenshot (`15 FPS | 4.13 GB | 7.73M splats`) confirmed shadows work cleanly and armor has zero holes, leaving foreground `Render 3` overdraw (`31.7–39.9 ms`, `Vertex 16.8–22.8 ms` + `Fragment 23.7–30.4 ms`) and `Render 6` shadow fragment overdraw (`11.37 ms`) as the main bottleneck. The initial single-pass `occludeSlice` raced reads against atomic writes within each slice (`DIFF sky max=143, bright(>170)>15=4,153`) and issued up to 49 random atomic loads per splat; separating `cullOccSlice` (1 `uchar` read from `tileSafe` built from strictly closer slices) from `accumOccSlice` eliminates both the race and the random load fan-out while preserving exact depth order and translucent edges. |
| D10 | 2026-12-25 | Add zero-dependency triangle mesh simplification (`MeshSimplifier`), `MeshLODPolicy`, `MeshPBR`-aligned optional `TriangleData` streams (keeping `colors` and `opacity` independently optional), optional vertex normals in `studioVertex`/`studioFragment`, and interactive per-instance LOD with hysteresis, shared GPU caches, LRU `maxCacheBytes` eviction, and strict `interactive: false` full-quality capture isolation. | Mesquette's TRELLIS.2 `1024_cascade` locomotive produced `15,724,552` triangles (`47.2M` across 3 clones, `20.1 GB` peak generation memory). Two-stage QEM clustering (above `600k`) + exact link-checked edge-collapse QEM avoids global edge dictionaries on multi-million-triangle inputs while preserving silhouettes, hard edges, boundaries, winding, UV seams, material partitions, and PBR channels without duplicating `MLX3DRuntime` material/PNG/USDZ types or adding external dependencies. Unweighted triangle-sampled `p99` point-to-plane + boundary-line `geometricError` avoids solver-weight inflation. Synthetic Release `15.7M`-triangle benchmark (`2056×2516`) built `[2.10M, 536k, 100k, 25k]` in `8.19 s` (`+527.8 MB` footprint delta, `+89.0 MB` GPU alloc) and cut GPU render times from `6.58–7.21 ms` to `0.05–0.64 ms` (`10.3×–90.1×` on 1x; `8.51 → 0.59 ms`, `14.4×` on 3x shared) with `0.19%–1.44%` silhouette diff; hero `z=1.0` stays on full `15.7M` at `1.5 px` error (`L1` engages slightly farther, or at `maxScreenErrorPixels >= 2.0`). Budgets remain starting defaults until validated against an exported TRELLIS.2 locomotive mesh. |
| D11 | 2026-12-25 | Add full metallic-roughness PBR shading (`TriangleMaterial`, `TriangleData.materials`/`textures`/`isPBR`, `pbrVertex`/`pbrFragment`) using Apple frameworks only (`ImageIO`, `Accelerate`), procedural analytic IBL, Khronos PBR Neutral tone mapping, shared straight-RGBA8 GPU textures per `MeshEntry` (excluded from `cachedMeshLODBytes`), and mutually exclusive two-pass `.blend` solid-region depth ordering (`alpha >= 254.5/255` writes depth before splats; `0 < alpha < 254.5/255` blends after splats with depth-read) with exact-range all-solid/all-translucent fast paths. | Matches `MLX3DRuntime.MeshPBR` semantics without adding a runtime dependency while keeping legacy meshes (`isPBR == false`) byte-for-byte unchanged on `studioVertex`/`studioFragment`. TRELLIS.2 emits `.blend` for all meshes even when solid surfaces carry `alpha == 1`; promoting solid regions to a depth-writing pass guarantees nearest solid geometry wins regardless of triangle order while keeping translucent regions properly composited over solid backing and behind/in-front of splats. Procedural analytic IBL and per-instance back-to-front `.blend` sorting avoid HDRI asset I/O and OIT overhead (overlapping strictly translucent `0 < alpha < 1` triangles inside one mesh are not per-triangle sorted). |
