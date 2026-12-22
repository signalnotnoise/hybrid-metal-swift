import Foundation

/// Immutable, tightly packed triangle mesh buffers ready for Metal upload.
///
/// All buffers use native little-endian layout with no `SIMD3` stride padding:
/// - `positions`: packed `Float32` XYZ triples (`12` bytes per vertex).
/// - `indices`: packed `UInt32` triangle indices (`12` bytes per triangle);
///   every index must be strictly less than the vertex count.
/// - `colors`: optional packed `Float32` RGBA vertex colors (`16` bytes per
///   vertex). When `nil`, triangles shade with a neutral gray base color.
///
/// `TriangleData` conforms to both `Sendable` and ``TriangleGeometry`` so it
/// can be built off the main actor and passed directly to
/// ``GaussianRenderer/Mesh``.
public final class TriangleData: Sendable, TriangleGeometry {
    let positions, indices: Data
    let colors: Data?

    /// Creates validated packed triangle buffers.
    ///
    /// - Parameters:
    ///   - positions: Packed `Float32` XYZ vertex coordinates. Must be
    ///     non-empty and a multiple of `12` bytes.
    ///   - indices: Packed `UInt32` triangle indices. Must be non-empty, a
    ///     multiple of `12` bytes, and contain only indices below
    ///     `positions.count / 12`.
    ///   - colors: Optional packed `Float32` RGBA vertex colors. When
    ///     non-`nil`, its byte length must equal `vertexCount * 16`.
    /// - Throws: ``GaussianRenderer/Failure`` if any byte length is empty,
    ///   misaligned, mismatched, or contains an out-of-bounds vertex index.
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

    /// Returns `self`, satisfying ``TriangleGeometry`` without copying.
    public func triangleData() -> TriangleData { self }
}
