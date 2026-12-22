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

## CI lanes

`.github/workflows/ci.yml` defines two lanes for pushes to `main` and pull
requests (`permissions: contents: read`, `persist-credentials: false`):

### `hosted` (default, `macos-26`)

Active on every push and PR while `signalnotnoise/hybrid-metal-swift` has no
repo-level Mac Studio runner attached:

1. Selects Xcode 26 (`/Applications/Xcode_26.6.app/Contents/Developer` when
   present) and prints `xcode-select -p`, `xcodebuild -version`, and
   `swift --version`.
2. Ensures the `MetalToolchain` component is installed (downloads it if missing).
3. Runs `node scripts/verify-kg.mjs`.
4. Runs `swift build`.
5. Runs `swift test` and fails if output contains `Test Case .* skipped` or
   `XCTSkip` (a skipped test is not a passing test).
6. Runs `xcodebuild build` for scheme `HybridMetal` against
   `generic/platform=iOS` and `generic/platform=visionOS`.

### `self-hosted` (optional Mac Studio matrix, Camino pattern)

Runs on `[self-hosted, macOS, mac-studio]` under `environment: mac-studio`
with three legs (`macOS`, `iOS`, `visionOS`), gated on:

```yaml
vars.ENABLE_STUDIO_CI == 'true' &&
(github.event_name == 'push' ||
 (github.event_name == 'pull_request' &&
  github.event.pull_request.head.repo.full_name == github.repository &&
  github.actor != 'dependabot[bot]'))
```

Fork PRs, `dependabot[bot]` PRs, and `pull_request_target` never run on the
Studio runner. Configure required-reviewer and branch-policy protection on the
`mac-studio` GitHub Environment (`Settings -> Environments -> mac-studio`)
before setting `ENABLE_STUDIO_CI=true` so unapproved PR code cannot run on the
persistent runner. Each leg isolates SwiftPM output, DerivedData, caches, module
cache, and temp files under `.hybrid-metal-ci/<run_id>-<attempt>-<platform>`
via [.github/scripts/ci-workspace.sh](../../.github/scripts/ci-workspace.sh),
with a per-ref and per-platform concurrency group and `if: always()` cleanup.

## Deterministic test suite (`HybridMetalTests`)

`Tests/HybridMetalTests/RenderingTests.swift` contains five deterministic tests
(no network, no live ML models, no external fixtures):

- `testRejectsIncompleteCloud`: asserts `GaussianCloud` rejects SH length
  mismatch for degree 1.
- `testRejectsNonPositiveOrNonFiniteScale`: asserts `GaussianCloud` rejects
  zero, negative, `NaN`, and `+Inf` scale values.
- `testRejectsNonUnitOrNonFiniteQuaternion`: asserts `GaussianCloud` rejects
  zero, unnormalized, `NaN`, and `+Inf` quaternions.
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
