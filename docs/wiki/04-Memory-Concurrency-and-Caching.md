# 04 — Memory, Concurrency, and Caching

Index: [../knowledge-graph.md](../knowledge-graph.md). Source:
[../../Sources/HybridMetal/GaussianRenderer.swift](../../Sources/HybridMetal/GaussianRenderer.swift).

## Concurrency and isolation model

`HybridMetal` builds in Swift 6 language mode (`swift-tools-version: 6.2`):

- **Off-actor setup:** `GaussianRenderer.prepare(_:)` and
  `GaussianRenderer.empty()` are marked `@concurrent` and return
  `sending GaussianRenderer`. Metal pipeline compilation, Accelerate min/max
  bounds scans, and initial `MTLBuffer` uploads happen off `@MainActor`, and
  ownership transfers cleanly without `@unchecked Sendable`.
- **Non-`Sendable` renderer:** `GaussianRenderer` is `nonisolated public final
  class` with no `Sendable` conformance.
- **`@MainActor` frame path:** `meshes`, `layers`, `bounds(_:)`,
  `discardViewportCache()`, `frame(...)`, and `TriangleGeometry.triangleData()`
  are `@MainActor`-isolated.
- **Single-queue serialization:** All command buffers come from one private
  `MTLCommandQueue`. The caller must commit returned buffers in order so the
  GPU never overlaps reads/writes to the shared private scratch buffers.

## GPU buffer ownership

| Buffer | Storage mode | Size | Lifetime |
| --- | --- | --- | --- |
| `inputs` (5 buffers: `xyz`, `scaling`, `quaternion`, `opacity`, `rgbSH`) | `.storageModeShared` | Matches input arrays (placeholder 1-splat cloud when `empty()`) | Immutable for renderer lifetime |
| `bins` | `.storageModePrivate` | `65,536 × 4` B (`256` KiB) | Reused per pass |
| `order` | `.storageModePrivate` | `data.count × 4` B | Reused per pass |
| `projected` | `.storageModePrivate` | `data.count × 48` B | Reused per pass |
| `arguments` | `.storageModePrivate` | `MemoryLayout<MTLDrawPrimitivesIndirectArguments>.stride` | Reused per pass |
| Mesh `vertices`, `indices`, optional `colors` | `.storageModeShared` | Matches `TriangleData` byte lengths | Cached by `ObjectIdentifier(geometry)` |

Every input and scratch allocation is checked against `device.maxBufferLength`
before creation; failures throw `GaussianRenderer.Failure`.

## Mesh buffer caching

On each `frame(...)` call:

1. `meshes` is pruned to the set of `ObjectIdentifier` keys present in `scene`.
2. Missing geometries invoke `geometry.triangleData()` on `@MainActor`, upload
   vertex/index/color buffers, and insert them into `meshes`.
3. Transform-only updates (`Mesh.model`) reuse the existing GPU buffers without
   reuploading.

## Interactive skybox layer caching

When `skybox: true` and `interactive: true`:

- Solar lighting angle for foreground shading and projected shadows quantizes
  to five-minute steps (`(hour * 12).rounded() / 12`) when `lightStrength > 0`,
  while sky gradients and water ripples remain continuous with `hour` and `time`.
- `city` (full-resolution transparent foreground) and `reflection`
  (half-resolution reflection or shadow texture, or aliased to `city` when
  unused) are cached against:
  - the full `camera` uniform array (note that background-only presets like
    `nebulaColor`, `starDensity`, `planet`, `planetRadius`, `world`, and `time`
    sit in `uniforms`, outside the cache key), and
  - pairwise equality of `scene` by `geometry === geometry` and `model == model`, and
  - equality of the full `transforms: [GaussianTransform]` array, so animated
    splat ranges miss the cache and re-render the foreground/reflection
    layers while unchanged transforms keep the hit, and
  - the `optimized` flag (`interactive && animated`), so pausing animation
    misses animated (quarter-resolution) layers and restores full quality.
- In animated water frames, the quarter-resolution reflection texture is
  rendered for 1 frame and reused for the next 2 while the camera, scene
  topology, and splat range layout are unchanged (transform-only changes
  are allowed and lag by at most 2 frames); the water composite still runs
  every frame, and paused/capture/orbit frames always render it fresh. The
  reflection focal scale follows the actual texture divisor (2 or 4).
- Under `interactive && animated`, stationary splat ranges also reuse their
  projected data and bin histogram across frames per view (foreground and
  reflection views keep separate projected buffers and 256 KiB histogram
  snapshots; the reflection buffer costs an extra `count × 48` B, allocated
  lazily only in this mode). Any non-optimized render invalidates the reuse
  state for the view it overwrites, so animation resuming after an
  inspection capture re-projects instead of trusting stale data.
- Animated land shadows allocate 32 bytes per input splat for the secondary
  buffer on first use. Water grows it to 48 bytes per splat if needed.
  Returning to land reuses that allocation and invalidates the water
  projection snapshot. The compact draw rebuilds all shadow ranges each
  frame the foreground changes. Empty clouds need no secondary allocation.
- When `skybox: false` and `interactive: true`, `layers` is cleared.
- When `interactive: false` (default for offscreen captures), `layers` is
  neither read nor updated, keeping captures isolated from interactive state.
- Call `discardViewportCache()` to immediately release both `meshes` and
  `layers`.
