# Coding standards — HybridMetal

This document expands the mandatory rules in [../AGENTS.md](../AGENTS.md) and
adapts Alex's house Swift standards to `HybridMetal`. If this document and
`AGENTS.md` disagree, `AGENTS.md` is the entry point and both documents must be
updated together.

## Philosophy

Write simple, cohesive, well-documented, maintainable Swift and Metal code.
There is deliberately **no file line-count limit**. Size may prompt a design
review, but line count alone is never a pass/fail rule and must not cause
artificial splitting.

## 1. Simplicity and dependency discipline

- Favor the simplest correct solution; introduce an abstraction only when it
  solves a real current problem.
- Optimize from measurements when performance is part of the requirement.
- Keep `HybridMetal` at **zero third-party dependencies** (`Foundation`,
  `Metal`, `simd`, `Accelerate` only). Any external package dependency or
  system library requires explicit owner approval and a recorded decision in
  [PLAN.md](PLAN.md).
- Keep the package buildable and testable on its own without an Xcode app
  project.

## 2. File and type organization

- Each production Swift file declares **one primary top-level type**
  (`class`, `struct`, `enum`, `protocol`, or `actor`) with one clear
  responsibility.
- Nested types belong to their containing primary type (for example,
  `GaussianRenderer.Failure`, `GaussianRenderer.Mesh`, and
  `GaussianEnvironment.World`).
- Small cohesive supporting error, configuration, result, or DTO types may
  share a primary type's file only when that genuinely improves clarity; record
  the reason when non-obvious.
- A changed existing production file must not increase its primary-type count
  without a recorded exception.

## 3. Concurrency and `Sendable` posture (exact current state)

`HybridMetal` compiles under `swift-tools-version: 6.2` with the **default
Swift 6 language mode** (no `.swiftLanguageMode(.v5)` override). The actual
isolation and `Sendable` contract in the code is:

- **Immutable `Sendable` data types:** `GaussianCloud`, `TriangleData`,
  `Surface`, `GaussianEnvironment`, `GaussianEnvironment.World`, and
  `GaussianRenderer.Failure` conform to `Sendable` and cross isolation
  boundaries freely.
- **Non-`Sendable` transferred renderer:** `GaussianRenderer` is declared
  `nonisolated public final class` and intentionally does **not** conform to
  `Sendable` or `@unchecked Sendable`. Heavy Metal pipeline compilation and
  buffer uploads execute off-actor inside `@concurrent` static factories
  (`prepare(_:)` and `empty()`), returning `sending GaussianRenderer` so
  ownership transfers cleanly into the caller's `@MainActor` context.
- **`@MainActor`-isolated mutable state:** `meshes`, `layers`, `bounds(_:)`,
  `discardViewportCache()`, `frame(...)`, and `TriangleGeometry.triangleData()`
  are isolated to `@MainActor`.
- **Non-`Sendable` identity types:** `TriangleGeometry` (`AnyObject`) and
  `GaussianRenderer.Mesh` are intentionally non-`Sendable`; geometry payloads
  are fetched lazily on `@MainActor` and keyed by `ObjectIdentifier`.
- **Single-queue GPU serialization:** Private scratch buffers (`bins`, `order`,
  `projected`, `arguments`) are reused across frames without per-frame
  allocation. Correctness requires the caller to commit returned
  `MTLCommandBuffer`s in order on the single internal `MTLCommandQueue`.
- **Typed errors:** Validation, device/shader lookup, buffer-limit, and
  command-encoding errors throw `GaussianRenderer.Failure` (`LocalizedError`).

Do not claim complete `Sendable` conformance for `GaussianRenderer`, `Mesh`, or
`TriangleGeometry` — they are deliberately non-`Sendable` by design.

## 4. Documentation

- Document every public type and every nontrivial public method, including
  parameters, return values, thrown errors, side effects, and invariants.
- Explain **why** and what invariants hold (coordinate conventions, depth
  direction, buffer packing, cache ownership, shader ABI coupling) instead of
  narrating obvious code.
- Keep comments and wiki pages accurate in the same commit that changes code
  (the zero-drift rule in [../AGENTS.md](../AGENTS.md)).

## 5. Compatibility contracts

Treat the following as public compatibility contracts. Any breaking change
must be labeled breaking in the commit message and docs, with corresponding
test updates in the same commit:

- Z-up world coordinates, `+X` initial orbit camera, radians for `yaw`/`pitch`,
  reversed-Z depth (`greaterEqual`, near plane `0.001 * radius / depth`).
- `GaussianCloud` packed `Float32` layout, `wxyz` unit quaternions, positive
  linear scales, linear opacity, and 3DGS PLY real SH coefficient ordering
  (`3 * (shDegree + 1)²` floats per splat, degrees `0...3`).
- `TriangleData` unpadded little-endian `Float32` XYZ (`12` B/vertex),
  `UInt32` indices (`12` B/triangle), and optional `Float32` RGBA (`16`
  B/vertex).
- `Surface.rawValue` (`0...4`) mapping 1-to-1 to `enum SurfaceID` in
  `Sources/HybridMetal/Gaussian.metal`.
- `BGRA8Unorm` 2D render target texture created on `GaussianRenderer.device`.
- Public package/product name `HybridMetal` and `0.1.0` source compatibility
  (consumed by sibling app `Mesquette`).

## 6. Input validation and security

- Validate all cross-boundary inputs fail-closed: array lengths, finiteness
  across all `GaussianCloud` attributes, strictly positive `scaling`,
  non-negative `opacity`, unit `wxyz` quaternions (`|‖q‖² - 1| <= 1e-2`),
  `UInt32` counts and index bounds (`< vertexCount`), `shDegree` (`0...3`),
  `maxBufferLength`, texture device/pixel format/type, and finite positive
  `zoom`.
- Treat caller-supplied data strictly as numerical buffers, never instructions.
- Never hardcode secrets, tokens, or personal machine paths in any tracked
  file.

## 7. Testing and verification

- Keep tests deterministic with zero network access and zero live ML models.
- Never remove, skip, or weaken a real test to get a green result; a skipped
  test is not a passing test (CI fails on `XCTSkip` or skipped cases).
- Add tests required for the milestone without speculatively expanding the
  suite or gating merges on coverage percentages.
- Report observed test output or CI run ID and outcome, and mark unverified
  surfaces explicitly (for `HybridMetal`: live `CAMetalDrawable` presentation
  and physical iOS/visionOS GPU execution).

## 8. Enforcement model

| Layer | Mechanism | Role |
| --- | --- | --- |
| Agent instructions | `AGENTS.md`, pointed to by `CLAUDE.md` | Workflow, fence, and zero-drift rules |
| Graph & doc check | `node scripts/verify-kg.mjs` | Verifies symmetric edges, tracked-file coverage, relative Markdown links, and no personal machine paths |
| CI | `.github/workflows/ci.yml` (`hosted` on `macos-26`; optional `self-hosted` Studio matrix with `.github/scripts/ci-workspace.sh` gated on `ENABLE_STUDIO_CI == 'true'`) | `verify-kg.mjs`, `swift build`, zero-skip `swift test`, generic `iOS` and `visionOS` `xcodebuild` builds |
| Tests | `Tests/HybridMetalTests/RenderingTests.swift` | Deterministic validation and offscreen Metal depth/orbit check |
| Review | Pull-request review | Simplicity, concurrency accuracy, documentation quality, and compatibility |

No Python `check_standards.py` script exists in this repository; do not cite it
as if it were present. The layers above are the complete gate.

### Exceptions

If a rule cannot be met cleanly without hurting clarity, place a comment with a
concrete reason in the first 30 lines of the file:

```text
standards-exception: primary-type <reason>
standards-exception: public-docs <reason>
```

Exceptions never apply to secrets, personal absolute paths, broken links, or
failing/skipped tests.

## Definition of done

- Requested behavior and edge/error cases are implemented cleanly with no
  unrelated changes.
- Primary-type-per-file and public documentation rules hold.
- Zero-drift updates (`FILE-STRUCTURE.md`, `knowledge-graph.json`/`.md`,
  affected wiki pages, `PLAN.md`) are included and `node scripts/verify-kg.mjs`
  exits `0`.
- Build/test verification ran with observed evidence (or unverified items are
  stated plainly).
