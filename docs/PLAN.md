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
  (`Foundation`, `Metal`, `simd`, `Accelerate`) with `Gaussian.metal` bundled
  as a resource.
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
  per splat. `GaussianRenderer.prepare(_:)` additionally enforces
  `count * (shDegree + 1)² <= UInt32.max` and `MTLDevice.maxBufferLength`.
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
  layers, and coverage-preserving splat LOD — main view culls only below
  0.80 projected px with opacity < 0.75, the quarter-resolution
  reflection/shadow view below 0.85 px with opacity < 0.8, and
  high-contribution splats are never culled), while captures and static
  frames keep full quality. Animated land shadows accumulate alpha directly
  from compact projected records. Foreground color and water still use
  global depth sorting. No camera or quality setting changes are required.
- **Triangle input:** `TriangleData` requires packed little-endian `Float32`
  XYZ (`12` B/vertex), `UInt32` indices (`12` B/triangle, every index
  `< vertexCount`), and optional `Float32` RGBA (`16` B/vertex).
- **Shader ABI:** `Surface.rawValue` (`0...4`) matches `enum SurfaceID` in
  `Sources/HybridMetal/Gaussian.metal`.
- **Render target & queue:** `BGRA8Unorm` 2D texture on `renderer.device`;
  returned `MTLCommandBuffer`s must be committed in order because private
  scratch buffers are shared on one queue.
- **Concurrency:** Swift 6 language mode; `@concurrent` `prepare(_:)` /
  `empty()` return `sending GaussianRenderer`; mutable caches and `frame(...)`
  run on `@MainActor`.

## 5. Milestones

| Milestone | Scope | State |
| --- | --- | --- |
| M0 (`0.1.0`) | Core `HybridMetal` renderer, `Gaussian.metal` shader bundle, packed input types, deterministic input validation and offscreen depth/orbit test | Complete (`229b0db`) |
| M0 setup pass | Manifest architecture header, pure-package `.gitignore`, one-primary-type-per-file split of `Scene.swift`, full public doc comments, `AGENTS.md`/`CLAUDE.md`/`docs/*` graph + verifier, hosted `macos-26` CI for macOS/iOS/visionOS | In review (`chore/house-repo-setup`) |
| Animation v1 (unreleased, local) | `GaussianTransform` per-range GPU similarity transforms for independently animated splat ranges (e.g. 4 aircraft + stationary city in Mesquette), one global sort, static framing/water, transforms in the interactive layer cache key; timeline sampling and playback stay in the host app | Implemented locally, not pushed/released |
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
