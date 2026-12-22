import Foundation

/// Packed per-splat attributes for 3D Gaussian rendering.
///
/// Attribute arrays are flat, tightly packed `Float` buffers indexed by splat
/// ordinal (`0..<count`):
/// - `xyz`: world-space center positions as `x, y, z` triples (Z-up convention).
/// - `scaling`: positive per-axis linear Gaussian standard deviations as
///   `sx, sy, sz` triples.
/// - `quaternion`: unit rotation quaternions in `w, x, y, z` order.
/// - `opacity`: linear alpha values per splat.
/// - `rgbSH`: real spherical harmonic RGB coefficients in increasing basis
///   order matching 3D Gaussian PLY, grouped by splat
///   (`3 * (shDegree + 1)²` floats per splat).
///
/// Instances are immutable value types and conform to `Sendable`, so they can
/// be constructed off the main actor and passed into
/// ``GaussianRenderer/prepare(_:)``.
public struct GaussianCloud: Sendable {
    let xyz, scaling, quaternion, opacity, rgbSH: [Float]

    /// Spherical harmonic degree represented by `rgbSH`, in `0...3`.
    public let shDegree: Int

    /// Total number of Gaussians in the cloud (equal to `opacity.count`).
    public var count: Int { opacity.count }

    /// Creates a validated Gaussian cloud.
    ///
    /// - Parameters:
    ///   - xyz: Packed Float32 positions of length `count * 3`.
    ///   - scaling: Packed Float32 positive axis scales of length `count * 3`.
    ///   - quaternion: Packed Float32 unit quaternions in `wxyz` order of
    ///     length `count * 4`.
    ///   - opacity: Linear opacity values, one per splat. Must be non-empty
    ///     and at most `Int(UInt32.max)`.
    ///   - rgbSH: Packed RGB spherical harmonic coefficients of length
    ///     `count * 3 * (shDegree + 1) * (shDegree + 1)`.
    ///   - shDegree: Spherical harmonic degree, in `0...3`.
    /// - Throws: ``GaussianRenderer/Failure`` if `opacity` is empty or exceeds
    ///   `UInt32.max`, if `shDegree` is outside `0...3`, or if any attribute
    ///   array length disagrees with `count` and `shDegree`.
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
