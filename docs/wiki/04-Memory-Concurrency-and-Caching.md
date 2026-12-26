# 04 — Memory, Concurrency, and Caching

Index: [../knowledge-graph.md](../knowledge-graph.md). Source:
[../../Sources/HybridMetal/GaussianRenderer.swift](../../Sources/HybridMetal/GaussianRenderer.swift).

## Concurrency and isolation model

`HybridMetal` builds in Swift 6 language mode (`swift-tools-version: 6.2`):

- **Off-actor setup and mesh simplification:** `GaussianRenderer.prepare(_:)`,
  `GaussianRenderer.empty()`, `MeshSimplifier.simplify(_:targetTriangleCount:options:)`,
  and `MeshSimplifier.buildLODChain(for:policy:)` are marked `@concurrent` and
  run off `@MainActor`. Metal pipeline compilation, Accelerate min/max bounds
  scans, and initial `MTLBuffer` uploads transfer ownership cleanly via
  `sending GaussianRenderer` without `@unchecked Sendable`.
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
| `inputs` (5 buffers: `xyz`, `scaling`, `quaternion`, `opacity`, `rgbSH`) | `.storageModeShared` | `xyz`/`scaling` `count × 12` B, `quaternion` `count × 16` B, `opacity` `count × 4` B, `rgbSH` `Float16` `count × 6 × (shDegree + 1)²` B (placeholder 1-splat cloud when `empty()`) | Immutable for renderer lifetime; multi-cloud `prepare(_:)` streams slices directly with zero host-side concatenation |
| `bins` | `.storageModePrivate` | `65,536 × 4` B (`256` KiB) | Reused per pass |
| `order` | `.storageModePrivate` | `data.count × 4` B | Reused per pass |
| `projected` | `.storageModePrivate` | `data.count × 32` B | Reused per pass (`half4`/`half2`/`half` packed `Projected`) |
| `sortKeys` | `.storageModePrivate` | `data.count × 4` B | Reused per pass (`bin + 1`, `0` when culled) |
| `arguments` | `.storageModePrivate` | `MemoryLayout<MTLDrawPrimitivesIndirectArguments>.stride` | Reused per pass |
| `projectedSecondary` | `.storageModePrivate` | `count × 24` B (shadow) or `count × 32` B (water) | Lazy under `interactive && animated` |
| `sortKeysSecondary` | `.storageModePrivate` | `count × 4` B | Lazy for animated water reflection; released on `discardViewportCache()` |
| `shadowCoverage` | `.storageModePrivate` | `target.width × target.height × 4` B | Lazy for animated land shadow saturation culling (`SHADOW_SAT = 1280`, tight `7×7` bbox); released on `discardViewportCache()` |
| `compactOrder` | `.storageModePrivate` | `count × 4` B | Lazy for animated foreground occlusion compaction; released on `discardViewportCache()` |
| `occCoverage` | `.storageModePrivate` | `target.width × target.height × 4` B | Lazy for animated foreground occlusion optical-depth tracking (`OCC_SAT = 1536`); released on `discardViewportCache()` |
| `tileRaw` | `.storageModePrivate` | `⌈W/2⌉ × ⌈H/2⌉` B | Lazy `2×2` raw saturation flags built after each `accumOccSlice`; released on `discardViewportCache()` |
| `tileSafe` | `.storageModePrivate` | `⌈W/2⌉ × ⌈H/2⌉` B | Lazy `3×3`/`5×5` safe tile bitmasks read by `cullOccSlice` (strictly from closer slices); released on `discardViewportCache()` |
| `occMeta` | `.storageModePrivate` | `512` B | Lazy indirect dispatch args and `K = 8` slice bounds for occlusion compaction; released on `discardViewportCache()` |
| Mesh `vertices`, `indices`, optional `colors` / `normals` / `uvs` / `half4` `pbrScalars` / `emissive` | `.storageModeShared` | Matches `TriangleData` byte lengths (`pbrScalars` packed `8` B/v when any scalar channel is present; submesh index/corner-UV reordering for multi-material PBR) | Cached by `ObjectIdentifier(geometry)` with shared simplified LOD chains (`lods`) bounded by `lodPolicy.maxCacheBytes` |
| Shared PBR PNG textures (`MeshEntry.textures`) | `.shared` (unified memory) / `.managed` | `.rgba8Unorm` (with `.rgba8Unorm_srgb` zero-copy view) + mipmaps generated on `cmd` once | Decoded straight unpremultiplied via `vImageBuffer_InitWithCGImage` (`CGImageAlphaInfo.last`) once per `MeshEntry`, shared across `original` and all `lods`, excluded from `cachedMeshLODBytes` eviction |

Every input and scratch allocation is checked against `device.maxBufferLength`
before creation; failures throw `GaussianRenderer.Failure`.

## Mesh buffer and adaptive LOD caching

On each interactive `frame(...)` call:

1. `meshes` is pruned to the set of `ObjectIdentifier` keys present in `scene`,
   cancelling any in-flight `lodTask` on evicted entries.
2. Missing geometries invoke `geometry.triangleData()` on `@MainActor`, decode
   any encoded PNG payloads in `data.textures` once into straight RGBA8
   `.rgba8Unorm` + `.rgba8Unorm_srgb` texture views (scanning per-channel
   `[min, max]` bytes for `.blend` solid/translucent fast-path classification),
   upload original vertex/index/attribute buffers (reordering indices and
   `.faceVarying` UVs into contiguous per-material submeshes for multi-material
   PBR meshes), and insert a `MeshEntry` into `meshes`. Mipmaps generate once
   on the active `MTLCommandBuffer` before `drawScene` samples them.
3. When `lodPolicy.enabled` and `original.triangleCount >= lodPolicy.minimumTrianglesForLOD`,
   a background `Task` runs `MeshSimplifier.buildLODChain(for:policy:)` off
   `@MainActor`. Completion rejects stale results whenever `Task.isCancelled`,
   `lodGeneration` advanced (via `discardViewportCache()` or a `lodPolicy`
   change), or the entry was pruned; otherwise simplified levels upload into
   shared GPU buffers, `evictLODCacheIfNeeded` enforces `lodPolicy.maxCacheBytes`
   (LRU-evicting inactive entries' simplified LODs first and never touching
   `original`), `layers` is invalidated, and `onMeshLODReady?()` fires.
4. Each `GaussianRenderer.Mesh` instance selects its LOD independently from
   projected object-space geometric error (`(err * worldScale / depth) * focal`)
   with `±hysteresis` deadband; selected levels are included in the `layers`
   cache key.
5. Transform-only updates (`Mesh.model`) reuse uploaded GPU buffers and shared
   LOD chains without reuploading. Offscreen captures (`interactive: false`)
   always draw `original` buffers and never touch `meshes` pruning,
   `instanceLODLevels`, `lodTask`, or `layers`.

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
- A content miss still reuses matching private color textures. Each redraw
  clears its attachments. A size change replaces only incompatible targets.
  A sky-only frame aliases the two color slots, so the next secondary pass
  checks identity before writing. Land invalidates the water reuse state.
- Mesh draws also retain one depth target per active pass. Removing the
  meshes releases those slots. Disabling the skybox releases the secondary
  depth slot and cached colors. The ordered command queue and tracked Metal
  hazards protect earlier reads when several frames are submitted. Captures
  get their own textures. Cache discard drops the renderer's references,
  while pending command buffers retain the resources they use.
- In animated water frames, the quarter-resolution reflection texture is
  rendered for 1 frame and reused for the next 2 while the camera, scene
  topology, and splat range layout are unchanged (transform-only changes
  are allowed and lag by at most 2 frames); the water composite still runs
  every frame, and paused/capture/orbit frames always render it fresh. The
  reflection focal scale follows the actual texture divisor (2 or 4).
- Under `interactive && animated`, stationary splat ranges also reuse their
  projected data, `sortKeys`, and bin histogram across frames per view
  (foreground and water reflection keep separate `projected`/`sortKeys`
  buffers and 256 KiB histogram snapshots; the reflection buffers cost an
  extra `count × 36` B allocated lazily only in this mode). Any
  non-optimized render invalidates the reuse state for the view it
  overwrites, so animation resuming after an inspection capture re-projects
  instead of trusting stale data.
- Animated land shadows allocate 24 bytes per input splat for the secondary
  buffer and `W × H × 4` bytes for `shadowCoverage` on first use. Water
  grows `projectedSecondary` to 32 bytes per splat if needed.
  Returning to land reuses that allocation and invalidates the water
  projection snapshot. The compact draw rebuilds all shadow ranges each
  frame the foreground changes. Empty clouds need no secondary allocation.
- When `skybox: false` and `interactive: true`, `layers` is cleared.
- When `interactive: false` (default for offscreen captures), `layers` is
  neither read nor updated, keeping captures isolated from interactive state.
- Call `discardViewportCache()` to cancel in-flight mesh LOD tasks and
  immediately release `meshes`, `instanceLODLevels`, `layers`, `depthTargets`,
  `sortKeysSecondary`, `shadowCoverage`, `compactOrder`, `occCoverage`,
  `tileRaw`, `tileSafe`, `occMeta`, `projectionStates`, and `reflectionReuse`.
