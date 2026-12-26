# Knowledge graph — HybridMetal

Human index for [knowledge-graph.json](knowledge-graph.json). Standards:
[CODING-STANDARDS.md](CODING-STANDARDS.md). Router:
[../AGENTS.md](../AGENTS.md). Plan and decisions: [PLAN.md](PLAN.md).
Platforms: macOS 15, iOS 18, visionOS 2 (declared once in
[../Package.swift](../Package.swift)). Swift tools 6.2, Swift 6 language mode.

Update rule: any commit that adds, moves, renames, or changes a file or public
API updates this graph, [FILE-STRUCTURE.md](FILE-STRUCTURE.md), and the
affected wiki pages **in the same commit**. Run `node scripts/verify-kg.mjs`
before committing; it must exit `0`.

## Shape

```mermaid
flowchart TD
  scene["scene-models (GaussianCloud, GaussianTransform, TriangleGeometry, TriangleData, TriangleMaterial, MeshLODPolicy, Surface, GaussianEnvironment)"]
  shaders["shaders (Gaussian.metal)"]
  renderer["renderer (GaussianRenderer, MeshSimplifier)"]
  tests["tests (HybridMetalTests: RenderingTests, MeshLODTests, MeshPBRTests)"]
  docs["docs-and-ci (Package.swift, docs, verify-kg.mjs, ci.yml)"]
  renderer --> scene
  renderer --> shaders
  tests --> renderer
  tests --> scene
```

## Where to find things

| Task | Location |
| --- | --- |
| Scope, non-goals, contracts, decisions (D1–D11) | [PLAN.md](PLAN.md) |
| Coding rules and exact Swift 6.2 concurrency posture | [CODING-STANDARDS.md](CODING-STANDARDS.md) |
| Canonical tracked tree and storage boundaries | [FILE-STRUCTURE.md](FILE-STRUCTURE.md) |
| Shader pipeline, compact animated ground shadows, sorting kernels, skybox compositor | [wiki/01-Architecture-and-Pipeline.md](wiki/01-Architecture-and-Pipeline.md) and [../Sources/HybridMetal/Gaussian.metal](../Sources/HybridMetal/Gaussian.metal) |
| Camera conventions, packed layouts, `SurfaceID` ABI | [wiki/02-Coordinate-and-Data-Contracts.md](wiki/02-Coordinate-and-Data-Contracts.md) |
| Gaussian attribute validation | [../Sources/HybridMetal/GaussianCloud.swift](../Sources/HybridMetal/GaussianCloud.swift) |
| Per-range splat transforms | [../Sources/HybridMetal/GaussianTransform.swift](../Sources/HybridMetal/GaussianTransform.swift) |
| Lazy triangle geometry protocol | [../Sources/HybridMetal/TriangleGeometry.swift](../Sources/HybridMetal/TriangleGeometry.swift) |
| Packed triangle buffer container + optional PBR streams/materials/textures | [../Sources/HybridMetal/TriangleData.swift](../Sources/HybridMetal/TriangleData.swift) |
| PBR material descriptors and channel selectors | [../Sources/HybridMetal/TriangleMaterial.swift](../Sources/HybridMetal/TriangleMaterial.swift) |
| Adaptive mesh LOD policy | [../Sources/HybridMetal/MeshLODPolicy.swift](../Sources/HybridMetal/MeshLODPolicy.swift) |
| Two-stage mesh simplifier (clustering + QEM) | [../Sources/HybridMetal/MeshSimplifier.swift](../Sources/HybridMetal/MeshSimplifier.swift) |
| Surface enum (`SurfaceID` ABI) | [../Sources/HybridMetal/Surface.swift](../Sources/HybridMetal/Surface.swift) |
| Backdrop presets (`earth`, `space`, `studio`, `void`) | [../Sources/HybridMetal/GaussianEnvironment.swift](../Sources/HybridMetal/GaussianEnvironment.swift) |
| Renderer lifecycle, persistent color and depth targets, scratch queue | [wiki/04-Memory-Concurrency-and-Caching.md](wiki/04-Memory-Concurrency-and-Caching.md) and [../Sources/HybridMetal/GaussianRenderer.swift](../Sources/HybridMetal/GaussianRenderer.swift) |
| Build, CI, test coverage, unverified surfaces | [wiki/03-Build-CI-and-Testing.md](wiki/03-Build-CI-and-Testing.md), [../Tests/HybridMetalTests/RenderingTests.swift](../Tests/HybridMetalTests/RenderingTests.swift), [../Tests/HybridMetalTests/MeshLODTests.swift](../Tests/HybridMetalTests/MeshLODTests.swift), and [../Tests/HybridMetalTests/MeshPBRTests.swift](../Tests/HybridMetalTests/MeshPBRTests.swift) |
| GitHub Actions workflow (`hosted` + gated `self-hosted` Studio matrix) | [../.github/workflows/ci.yml](../.github/workflows/ci.yml) |
| Self-hosted Mac Studio scratch isolation and cleanup | [../.github/scripts/ci-workspace.sh](../.github/scripts/ci-workspace.sh) |
| Knowledge-graph integrity checker | [../scripts/verify-kg.mjs](../scripts/verify-kg.mjs) |
