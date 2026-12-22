// swift-tools-version: 6.2
import PackageDescription

// HybridMetal — Metal renderer for opaque triangle meshes and translucent 3D Gaussian splats.
//
// One library product, one dependency direction:
//   HybridMetal (library, Apple system frameworks only, zero third-party dependencies; bundles Gaussian.metal)
//     <- HybridMetalTests (XCTest target)
//
// macOS 15, iOS 18, and visionOS 2 floors are declared here once and quoted the
// same way in the docs. Swift tools 6.2 with default Swift 6 language mode is
// required for `@concurrent` async preparation returning `sending GaussianRenderer`.
let package = Package(
    name: "HybridMetal",
    platforms: [.macOS(.v15), .iOS(.v18), .visionOS(.v2)],
    products: [.library(name: "HybridMetal", targets: ["HybridMetal"])],
    targets: [
        .target(name: "HybridMetal", resources: [.process("Gaussian.metal")]),
        .testTarget(name: "HybridMetalTests", dependencies: ["HybridMetal"])
    ]
)
