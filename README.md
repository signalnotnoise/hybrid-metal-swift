# HybridMetal

Render opaque triangle meshes and translucent 3D Gaussian splats together in a Metal texture. The library provides a shared Z-up orbit camera, depth testing, spherical harmonics through degree 3, Earth and space skies, studio and void backgrounds, projected ground shadows and animated water reflections.

Swift 6.2 or newer. Targets macOS 15, iOS 18 and visionOS 2 or later. Uses Apple frameworks with no external package dependencies. The shader ships in the library resource bundle.

## Getting started

In Xcode, add `https://github.com/signalnotnoise/hybrid-metal-swift.git` as a package dependency and link the `HybridMetal` product. For a SwiftPM manifest, use

```swift
.package(url: "https://github.com/signalnotnoise/hybrid-metal-swift.git", from: "0.1.0")
```

Add `.product(name: "HybridMetal", package: "hybrid-metal-swift")` to your target dependencies. Use a BGRA8Unorm render target on the renderer's device.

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

- The camera starts on +X, looks at the combined bounds and orbits around +Z. Angles are radians. Clock hours and animation seconds are independent.
- Pass packed Float32 positions, positive axis scales, unit quaternions in wxyz order, linear opacity and RGB spherical harmonic coefficients to `GaussianCloud`. Each point needs 3 × (degree + 1)² color values.
- Use `TriangleData` with packed Float32 XYZ, UInt32 triangle indices and optional Float32 RGBA vertex colors. Avoid padded SIMD3 storage. Triangles are opaque. Supply local bounds and a world matrix to `GaussianRenderer.Mesh`. Instances can share one geometry object.
- Implement `TriangleGeometry` to load packed buffers lazily. Use a new geometry identity when replacing data. No buffers are reuploaded for a transform-only change.
- Set `skybox: true` to use `GaussianEnvironment`. Only Earth draws a ground or water plane. Splats use center depth against triangles, so very large splats can show approximate intersections.

Run `swift test` on a Mac with Metal for a mixed depth and orbit render plus malformed input checks. See [RenderingTests](Tests/HybridMetalTests/RenderingTests.swift) for a complete offscreen example.

## License

MIT. See [LICENSE](LICENSE).
