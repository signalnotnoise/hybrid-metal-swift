# 03 — Build, CI, and Testing

Index: [../knowledge-graph.md](../knowledge-graph.md). Workflow:
[../../.github/workflows/ci.yml](../../.github/workflows/ci.yml). Tests:
[../../Tests/HybridMetalTests/RenderingTests.swift](../../Tests/HybridMetalTests/RenderingTests.swift).

## Local commands

```bash
swift build
swift test
xcodebuild -scheme HybridMetal -destination 'generic/platform=iOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO build
xcodebuild -scheme HybridMetal -destination 'generic/platform=visionOS' -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO build
node scripts/verify-kg.mjs
```

Platforms declared once in [../../Package.swift](../../Package.swift): macOS
15, iOS 18, visionOS 2 (`swift-tools-version: 6.2`, Swift 6 language mode).

Note: `xcodebuild` compiles `Gaussian.metal` at build time and requires the
`MetalToolchain` Xcode component. Command-line `swift test` copies
`Gaussian.metal` into `Bundle.module` and compiles it at runtime.

## CI of record

`.github/workflows/ci.yml` runs on GitHub-hosted `macos-26` (public repository,
no self-hosted Studio runners attached) for every push to `main` and every pull
request:

1. Checks out with `persist-credentials: false` and `contents: read`.
2. Selects Xcode 26 (`/Applications/Xcode_26.6.app/Contents/Developer` when
   present) and prints `xcode-select -p`, `xcodebuild -version`, and
   `swift --version`.
3. Ensures the `MetalToolchain` component is installed (downloads it if missing).
4. Runs `node scripts/verify-kg.mjs`.
5. Runs `swift build`.
6. Runs `swift test` and fails if output contains `Test Case .* skipped` or
   `XCTSkip` (a skipped test is not a passing test).
7. Runs `xcodebuild build` for scheme `HybridMetal` against
   `generic/platform=iOS` and `generic/platform=visionOS`.

## Deterministic test suite (`HybridMetalTests`)

`Tests/HybridMetalTests/RenderingTests.swift` contains three deterministic
tests (no network, no live ML models, no external fixtures):

- `testRejectsIncompleteCloud`: asserts `GaussianCloud` rejects SH length
  mismatch for degree 1.
- `testRejectsInvalidIndex`: asserts `TriangleData` rejects an out-of-bounds
  index (`3` with `3` vertices).
- `testMixedDepthAndOrbit`: creates a red Gaussian splat at the origin and a
  triangle at `x = 0.5`, renders into a `129 × 129` `BGRA8Unorm` shared texture
  at `yaw = 0` and `yaw = π` with `skybox: true`, and checks the center pixel
  confirms reversed-Z occlusion from both directions. Skips only when
  `MTLCreateSystemDefaultDevice()` is `nil` (treated as CI failure by the
  zero-skip check).

## Unverified surfaces

`swift test` and generic `xcodebuild` builds do **not** verify:

- Live `CAMetalDrawable` presentation or display-loop cadence inside a host app.
- Physical iOS or visionOS GPU execution and visual appearance across real
  scenes.
- Interactive cache hit ratios or large-cloud frame-time budgets.

Changes affecting those paths must be tested in a host app (such as `Mesquette`)
on the target device and reported explicitly.
