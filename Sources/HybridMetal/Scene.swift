import Foundation
import simd

/// Packed, per-splat attributes. Quaternions use wxyz order. SH coefficients
/// are RGB triples in increasing basis order, grouped by splat.
public struct GaussianCloud: Sendable {
    let xyz, scaling, quaternion, opacity, rgbSH: [Float]
    public let shDegree: Int
    public var count: Int { opacity.count }

    public init(xyz: [Float], scaling: [Float], quaternion: [Float], opacity: [Float],
                rgbSH: [Float], shDegree: Int) throws {
        let n = opacity.count
        guard n > 0, n <= Int(UInt32.max), (0...3).contains(shDegree),
              xyz.count == n * 3, scaling.count == n * 3, quaternion.count == n * 4,
              rgbSH.count == n * 3 * (shDegree + 1) * (shDegree + 1) else {
            throw GaussianRenderer.Failure("Invalid Gaussian attribute lengths or SH degree.")
        }
        self.xyz = xyz
        self.scaling = scaling
        self.quaternion = quaternion
        self.opacity = opacity
        self.rgbSH = rgbSH
        self.shDegree = shDegree
    }
}

/// Stable identity permits instances to share an upload. Replace the object
/// when geometry changes. Data is requested only on a GPU cache miss.
public protocol TriangleGeometry: AnyObject {
    @MainActor func triangleData() throws -> TriangleData
}

/// Tightly packed Float32 XYZ positions, UInt32 triangle indices and optional Float32 RGBA.
public final class TriangleData: Sendable, TriangleGeometry {
    let positions, indices: Data
    let colors: Data?

    public init(positions: Data, indices: Data, colors: Data? = nil) throws {
        let count = positions.count / 12
        guard count > 0, positions.count.isMultiple(of: 12),
              !indices.isEmpty, indices.count.isMultiple(of: 12),
              colors == nil || colors?.count == count * 16,
              indices.withUnsafeBytes({ bytes in
                  stride(from: 0, to: bytes.count, by: 4).allSatisfy {
                      bytes.loadUnaligned(fromByteOffset: $0, as: UInt32.self) < count
                  }
              }) else { throw GaussianRenderer.Failure("Invalid triangle attributes or index.") }
        self.positions = positions
        self.indices = indices
        self.colors = colors
    }

    public func triangleData() -> TriangleData { self }
}

public enum Surface: Int, CaseIterable, Sendable {
    case sky, water, ground, sand, grass
}

public struct GaussianEnvironment: Equatable, Sendable {
    public enum World: String, CaseIterable, Sendable { case earth, space, studio, void }
    public var world: World = .earth
    public var starDensity: Float = 0.85
    public var nebulaColor = SIMD3<Float>(84, 43, 136) / 255
    public var planet = true
    public var planetRadius: Float = 0.26
    public var sunIntensity: Float = 1.4
    public var ambientLight: Float = 0.35

    public init() {}
}
