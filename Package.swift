// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "HybridMetal",
    platforms: [.macOS(.v15), .iOS(.v18), .visionOS(.v2)],
    products: [.library(name: "HybridMetal", targets: ["HybridMetal"])],
    targets: [
        .target(name: "HybridMetal", resources: [.process("Gaussian.metal")]),
        .testTarget(name: "HybridMetalTests", dependencies: ["HybridMetal"])
    ]
)
