# AGENTS.md — HybridMetal

Router for the `hybrid-metal-swift` repository. Read the linked docs before
broad searches. This setup follows Alex's house Swift package pattern
(`AGENTS.md` router, coding standards, plan, file map, knowledge graph, and
numbered wiki pages).

## Identity and scope

`HybridMetal` (`signalnotnoise/hybrid-metal-swift`, public, MIT) is a
dependency-free SwiftPM library that renders opaque triangle meshes and
translucent 3D Gaussian splats together into a caller-supplied Metal texture.
One library product, one dependency direction:

```text
HybridMetal (Apple frameworks only; bundles Gaussian.metal)
  <- HybridMetalTests
```

Platforms: macOS 15, iOS 18, visionOS 2 — declared once in
[Package.swift](Package.swift). Swift tools 6.2, default Swift 6 language
mode (required for `@concurrent` async preparation returning
`sending GaussianRenderer`).

Non-goals (the fence — see [docs/PLAN.md](docs/PLAN.md) §2):

- Not an asset file parser or exporter (no PLY, OBJ, USDZ, or safetensors I/O)
  and not an ML inference runtime (`shap-e-mlx-swift`, `triposr-mlx-swift`,
  `flito-mlx-swift`, and `mlx-3d-runtime-swift` own generation and export).
- Not a SwiftUI view wrapper, windowing shell, or display-loop owner (the host
  app owns `CAMetalLayer` / `MTKView` / Compositor Services and commits
  returned `MTLCommandBuffer`s in order).
- Not a per-fragment order-independent transparency solver (splats sort into
  65,536 depth bins by center depth and depth-test against opaque triangles
  without writing depth).
- Zero network access, zero disk persistence, zero telemetry or credentials,
  and zero background timers or daemons — all scene data stays in
  caller-supplied process and GPU memory.

## Documentation index

- [docs/PLAN.md](docs/PLAN.md): scope, non-goals, contracts, milestones, and
  decision log (D1–D5).
- [docs/CODING-STANDARDS.md](docs/CODING-STANDARDS.md): mandatory coding
  standards, exact Swift 6.2 concurrency posture, and enforcement model.
- [docs/FILE-STRUCTURE.md](docs/FILE-STRUCTURE.md): canonical tracked tree and
  storage boundaries.
- [docs/knowledge-graph.md](docs/knowledge-graph.md): human index for
  [docs/knowledge-graph.json](docs/knowledge-graph.json).
- Wiki pages:
  - [docs/wiki/01-Architecture-and-Pipeline.md](docs/wiki/01-Architecture-and-Pipeline.md)
  - [docs/wiki/02-Coordinate-and-Data-Contracts.md](docs/wiki/02-Coordinate-and-Data-Contracts.md)
  - [docs/wiki/03-Build-CI-and-Testing.md](docs/wiki/03-Build-CI-and-Testing.md)
  - [docs/wiki/04-Memory-Concurrency-and-Caching.md](docs/wiki/04-Memory-Concurrency-and-Caching.md)

## Build and test

```bash
swift build
swift test
xcodebuild -scheme HybridMetal -destination 'generic/platform=iOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO build
xcodebuild -scheme HybridMetal -destination 'generic/platform=visionOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO build
node scripts/verify-kg.mjs
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) defines two lanes
for pushes to `main` and pull requests:

- **`hosted` (default, `macos-26`):** ensures the Metal toolchain component is
  available, runs `node scripts/verify-kg.mjs`, `swift build`, `swift test`
  (failing on any skipped test), and builds scheme `HybridMetal` for
  `generic/platform=iOS` and `generic/platform=visionOS`.
- **`self-hosted` (optional Mac Studio matrix, Camino pattern):** runs
  `macOS`, `iOS`, and `visionOS` legs on `[self-hosted, macOS, mac-studio]`
  with per-run scratch isolation via
  [.github/scripts/ci-workspace.sh](.github/scripts/ci-workspace.sh) under
  `.hybrid-metal-ci/<run_id>-<attempt>-<platform>`. Gated on
  `vars.ENABLE_STUDIO_CI == 'true'`, the `mac-studio` GitHub Environment
  (for required-reviewer / branch-policy approval), and same-repository
  pushes/PRs excluding `dependabot[bot]` (never fork PRs or
  `pull_request_target`) so PRs stay green while no repo-level Studio runner is
  registered on `signalnotnoise/hybrid-metal-swift`.

What `swift test` does **not** cover: live `CAMetalDrawable` presentation,
display-loop cadence, and physical iOS or visionOS GPU execution. Changes that
touch presentation, shader compatibility on mobile GPUs, or platform-specific
Metal behavior require a host-app run on the target device and must be reported
as unverified until run.

## Zero-drift rule

Process is **Implement -> Test -> Document**. Any commit that adds, moves,
renames, or changes a file or public API must update, in that same commit:

- [docs/FILE-STRUCTURE.md](docs/FILE-STRUCTURE.md) when the tracked tree
  changes,
- [docs/knowledge-graph.json](docs/knowledge-graph.json) and
  [docs/knowledge-graph.md](docs/knowledge-graph.md) — every tracked file
  belongs to at least one node's `modules`, and edges stay mutual inverses,
- the affected `docs/wiki/*.md` pages,
- [docs/PLAN.md](docs/PLAN.md) when a decision changes or a milestone moves.

Run `node scripts/verify-kg.mjs` before committing; it must exit `0`. No done
claim without observed build/test evidence and updated docs.
