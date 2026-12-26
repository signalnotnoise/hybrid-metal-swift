# HybridMetal

Render opaque triangle meshes and translucent 3D Gaussian splats together in a Metal texture. The library provides a shared Z-up orbit camera, depth testing, spherical harmonics through degree 3, Earth and space skies, studio and void backgrounds, projected ground shadows and animated water reflections.

Swift tools 6.2 (Swift 6 language mode). Targets macOS 15, iOS 18 and visionOS 2 or later, declared once in [Package.swift](Package.swift). Uses Apple frameworks only (`Foundation`, `Metal`, `simd`, `Accelerate`, `ImageIO`) with no third-party package dependencies. The shader ships in the library resource bundle.

## Getting started

In Xcode, add `https://github.com/signalnotnoise/hybrid-metal-swift.git` as a package dependency and link the `HybridMetal` product. For a SwiftPM manifest, use

```swift
.package(url: "https://github.com/signalnotnoise/hybrid-metal-swift.git", from: "0.1.0")
```

Add `.product(name: "HybridMetal", package: "hybrid-metal-swift")` to your target dependencies. Use a `BGRA8Unorm` 2D render target on the renderer's device.

```swift
import HybridMetal
import Metal
import QuartzCore

@MainActor
func render(_ drawable: CAMetalDrawable, with renderer: GaussianRenderer,
            meshes: [GaussianRenderer.Mesh], seconds: Float) throws {
    let command = try renderer.frame(texture: drawable.texture, yaw: 0, pitch: 0.15,
                                     skybox: true, surface: .water, time: seconds,
                                     hour: 17.5, interactive: true, scene: meshes)
    command.present(drawable)
    command.commit()
}
```

Create a renderer once with `try await GaussianRenderer.empty()` for meshes alone or `try await GaussianRenderer.prepare(cloud)` for a `GaussianCloud`. Reuse it across frames. The caller owns the display loop and must commit command buffers in order. Use `interactive: true` for cached foreground layers and the default for independent offscreen captures.

## Input conventions

- The camera starts on `+X`, looks at the combined bounds and orbits around `+Z`. Angles are radians. Clock hours and animation seconds are independent.
- Pass packed Float32 positions, positive axis scales, unit quaternions in `wxyz` order, linear opacity and RGB spherical harmonic coefficients to `GaussianCloud`. Each point needs `3 × (degree + 1)²` color values.
- Use `TriangleData` with packed Float32 XYZ, UInt32 triangle indices and optional Float32 RGBA vertex colors (plus optional PBR-aligned `opacity`, unit `normals`, `.vertex`/`.faceVarying` `uvs`, `materialIDs`, `metallic`, `roughness`, `occlusion`, `emissive`, `materials: [TriangleMaterial]?` and encoded RGB/RGBA PNG `textures: [Data]`). Avoid padded `SIMD3` storage. Legacy meshes (`isPBR == false`) use the unchanged opaque `studioVertex`/`studioFragment` shader. PBR meshes (`isPBR == true`) support sRGB-to-linear base color/emission, linear metallic/roughness/opacity/occlusion, tangent-space normal mapping, `.opaque`/`.mask`/`.blend` alpha without double opacity, and two-pass `.blend` depth ordering (nearest `alpha == 1` solid regions write depth before splats and translucent surfaces). Supply local bounds and a world matrix to `GaussianRenderer.Mesh`. Instances can share one geometry object.
- Interactive triangle rendering builds shared simplified LOD chains off the main actor via `MeshSimplifier` according to `renderer.lodPolicy` (`MeshLODPolicy`, default `[2_000_000, 500_000, 100_000, 25_000]` triangles with projected-error hysteresis and a `512 MiB` cache budget). Hook `renderer.onMeshLODReady` to redraw paused views once background simplification completes. Offscreen captures (`interactive: false`) always render full-resolution original geometry.
- Implement `TriangleGeometry` to load packed buffers lazily. Use a new geometry identity when replacing data. No buffers are reuploaded for a transform-only change.
- Animate splat entities without rebuilding the cloud by passing `transforms: [GaussianTransform]` to `frame(...)`: one similarity transform (translation, unit `wxyz` rotation, uniform scale) per contiguous splat range, applied on the GPU with one global depth sort. Non-empty range lists must partition the whole cloud in order; the host app owns timeline sampling and playback. For animated playback also pass `framingBounds:` (world bounds of base placements) and `animated: true` with `interactive: true` to enable stationary-range projection reuse, quarter-resolution reflections, and sub-pixel splat LOD; captures keep full quality.
- Set `skybox: true` to use `GaussianEnvironment`. Only Earth draws a ground or water plane. Splats use center depth against triangles, so very large splats can show approximate intersections.

## Build and test

```bash
swift build
swift test
```

Generic cross-platform builds matching CI (requires the Metal toolchain component when building with `xcodebuild`):

```bash
xcodebuild -scheme HybridMetal -destination 'generic/platform=iOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO build
xcodebuild -scheme HybridMetal -destination 'generic/platform=visionOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO build
```

Verify the documentation knowledge graph and Markdown links:

```bash
node scripts/verify-kg.mjs
```

`swift test` runs deterministic input validation and a Metal offscreen mixed depth and orbit render check (see [RenderingTests](Tests/HybridMetalTests/RenderingTests.swift)). It does not cover live `CAMetalDrawable` display-loop presentation or physical iOS and visionOS GPU execution; those require a host app run on the target device.

## Current status

Tag `0.1.0` (M0) ships the core `HybridMetal` library with packed Gaussian and triangle input types, shader-bundled Metal rendering, deterministic unit tests, repository documentation, and GitHub Actions CI across macOS, iOS, and visionOS. It does not include file I/O, ML model inference, or a SwiftUI host shell.

See [AGENTS.md](AGENTS.md) for repository routing and coding standards, and [docs/PLAN.md](docs/PLAN.md) for architecture scope, non-goals, milestones, and decisions.

## License

MIT. See [LICENSE](LICENSE).
