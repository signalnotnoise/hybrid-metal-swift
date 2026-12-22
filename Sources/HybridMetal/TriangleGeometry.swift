/// Source of packed triangle buffers cached by object identity in ``GaussianRenderer``.
///
/// ``GaussianRenderer`` keys uploaded GPU vertex, index, and color buffers by
/// `ObjectIdentifier(self)`, so multiple ``GaussianRenderer/Mesh`` instances
/// referencing the same object share a single GPU upload and transform-only
/// updates perform no reupload. Replace the conforming object with a new
/// instance when underlying geometry bytes change.
///
/// This protocol is deliberately class-bound and not `Sendable`:
/// ``triangleData()`` is invoked lazily on `@MainActor` only on a GPU cache
/// miss.
public protocol TriangleGeometry: AnyObject {
    /// Returns validated, tightly packed triangle buffers for GPU upload.
    ///
    /// Called only on a renderer cache miss for this object's identity.
    ///
    /// - Returns: A ``TriangleData`` payload holding positions, indices, and
    ///   optional vertex colors.
    /// - Throws: Any error encountered while loading or validating the mesh
    ///   buffers.
    @MainActor func triangleData() throws -> TriangleData
}
