# File structure — HybridMetal

Canonical map of the repository. Scope, contracts, and decisions live in
[PLAN.md](PLAN.md); detailed design lives in the
[wiki](wiki/01-Architecture-and-Pipeline.md); the machine-readable symbol and
dependency index is [knowledge-graph.json](knowledge-graph.json) (human index:
[knowledge-graph.md](knowledge-graph.md)).

## Storage boundaries

| Boundary | What it owns | Versioned by |
| --- | --- | --- |
| This GitHub repository | SwiftPM manifest, library source, Metal shader, unit tests, docs, graph checker, CI workflow | Git commit |
| Local ignored directories | `.build/`, `.swiftpm/`, `.hybrid-metal-ci/`, `DerivedData/`, `xcuserdata/`, `*.xcworkspace`, locally generated `*.xcodeproj`, `.DS_Store` | Nothing; regenerate |
| Host applications | Display loop, `CAMetalDrawable` targets, asset parsing/export, ML inference, and user data | The host application |

## Tracked tree

```text
hybrid-metal-swift/
├── .github/
│   ├── scripts/
│   │   └── ci-workspace.sh                           Per-run scratch isolation and cleanup for the self-hosted Mac Studio lane
│   └── workflows/
│       └── ci.yml                                    Hosted macos-26 CI + gated self-hosted Mac Studio matrix (macOS, iOS, visionOS)
├── .gitignore                                        Pure SwiftPM package ignore rules (ignores local *.xcodeproj)
├── AGENTS.md                                         Repository router, non-goals fence, and zero-drift rule
├── CLAUDE.md                                         One-line pointer to AGENTS.md
├── LICENSE                                           MIT license
├── Package.swift                                     Manifest: tools 6.2, Swift 6 mode, macOS 15 / iOS 18 / visionOS 2
├── README.md                                         Overview, integration snippet, input conventions, build/test, status
├── Sources/
│   └── HybridMetal/                                  Single library target (Apple frameworks only, zero third-party deps)
│       ├── Gaussian.metal                            Compute kernels (project/scan/order) + legacy/PBR triangle, splat, and sky render shaders
│       ├── GaussianCloud.swift                       Sendable packed per-splat attribute container and validator
│       ├── GaussianEnvironment.swift                 Sendable backdrop preset config and nested World enum
│       ├── GaussianRenderer.swift                    Renderer class, Failure/Mesh nested types, @concurrent init, @MainActor frame encoding
│       ├── GaussianTransform.swift                   Equatable/Sendable per-range splat similarity transform for frame(transforms:)
│       ├── MeshLODPolicy.swift                       Equatable/Sendable adaptive mesh LOD target, error, hysteresis, and budget policy
│       ├── MeshSimplifier.swift                      Two-stage @concurrent attribute-/seam-preserving mesh simplifier (clustering + QEM)
│       ├── Surface.swift                             Surface mode enum (rawValue ABI mirrors SurfaceID in Gaussian.metal)
│       ├── TriangleData.swift                        Sendable packed Float32/UInt32 triangle + optional PBR attribute/material payload
│       ├── TriangleGeometry.swift                    Class-bound lazy geometry protocol cached by ObjectIdentifier
│       └── TriangleMaterial.swift                    Equatable/Sendable metallic-roughness PBR material descriptor and channel selectors
├── Tests/
│   └── HybridMetalTests/
│       ├── MeshLODTests.swift                        Deterministic PBR validation, simplification, LOD selection, hysteresis, and capture tests
│       ├── MeshPBRTests.swift                        Deterministic GPU PBR shading, alpha/two-pass blend, PNG map, normal, and LOD/capture tests
│       └── RenderingTests.swift                      Deterministic validation tests + offscreen Metal depth/orbit test
├── docs/
│   ├── CODING-STANDARDS.md                           Mandatory Swift/Metal standards, exact concurrency posture, enforcement
│   ├── FILE-STRUCTURE.md                             This canonical repository map
│   ├── PLAN.md                                       Scope, non-goals, public contracts, milestones, decision log (D1–D11)
│   ├── knowledge-graph.json                          Machine-readable node/edge/module graph
│   ├── knowledge-graph.md                            Human index with Mermaid diagram and navigation table
│   └── wiki/
│       ├── 01-Architecture-and-Pipeline.md           Shader loading, 3-kernel sort, reversed-Z pass, skybox compositor
│       ├── 02-Coordinate-and-Data-Contracts.md       Camera math, packed buffer layouts, SurfaceID ABI, render target contract
│       ├── 03-Build-CI-and-Testing.md                Local & CI commands, test coverage, unverified device surfaces
│       └── 04-Memory-Concurrency-and-Caching.md      @concurrent/sending/@MainActor model, scratch buffers, caches
└── scripts/
    └── verify-kg.mjs                                 Zero-dependency Node check for edges, paths, coverage, links, and hygiene
```

## Notes

- One-way dependency direction: `HybridMetal <- HybridMetalTests`.
- `Package.resolved` is intentionally absent because the package has zero
  external dependencies.
- Self-hosted CI (`.github/scripts/ci-workspace.sh`) keeps SwiftPM output,
  Xcode DerivedData, package caches, and temp files in a gitignored
  `.hybrid-metal-ci/<run_id>-<attempt>-<platform>` directory under the checkout
  and deletes that directory (plus `.build` and `.swiftpm`) when the job ends.
- `Sources/HybridMetal/Scene.swift` from `0.1.0` was split into
  `GaussianCloud.swift`, `TriangleGeometry.swift`, `TriangleData.swift`,
  `Surface.swift`, and `GaussianEnvironment.swift` to satisfy one primary type
  per file while keeping the public `HybridMetal` module API unchanged.
