import Foundation

/// Configuration governing background mesh simplification, per-instance LOD
/// selection, hysteresis, attribute preservation, and GPU LOD cache budgets.
///
/// All numeric fields are sanitized on initialization so policies remain safe
/// to pass across isolation boundaries and into ``GaussianRenderer/lodPolicy``.
/// Assigning a changed policy cancels in-flight background LOD builds and
/// clears previously cached simplified GPU buffers without touching original
/// geometry.
public struct MeshLODPolicy: Equatable, Sendable {
    /// Enables background simplification and interactive per-instance LOD
    /// selection. Offscreen captures (`interactive: false`) always draw
    /// full-resolution original geometry regardless of this flag.
    public var enabled: Bool

    /// Minimum triangle count required before a mesh qualifies for background
    /// LOD generation. Smaller meshes render at full resolution.
    public var minimumTrianglesForLOD: Int

    /// Descending target triangle counts for simplified LOD levels. Targets
    /// are sorted descending, deduplicated, and filtered to strictly positive
    /// values on initialization. Default starting budgets match the
    /// TRELLIS.2 locomotive test (`2M`, `500k`, `100k`, `25k`).
    public var targetTriangleCounts: [Int]

    /// Maximum tolerated projected geometric error in screen pixels before
    /// stepping to a finer LOD level.
    public var maxScreenErrorPixels: Float

    /// Secondary projected triangle-edge density guideline in pixels. Used
    /// only when comparing acceptable levels so overly coarse error bounds
    /// cannot drop silhouette detail close to the camera.
    public var targetPixelsPerTriangleEdge: Float

    /// Fractional deadband (`0...0.45`) preventing rapid oscillation between
    /// adjacent LOD levels. Moving coarser requires projected error
    /// `<= maxScreenErrorPixels * (1 - hysteresis)`; staying or moving finer
    /// allows up to `maxScreenErrorPixels * (1 + hysteresis)`.
    public var hysteresis: Float

    /// Dihedral angle threshold in degrees (`1...179`) above which shared
    /// edges are treated as hard creases and weighted during simplification.
    public var hardEdgeAngleDegrees: Float

    /// Locks/weights open boundary and non-manifold edges to prevent holes and
    /// preserve silhouettes.
    public var preserveBoundaries: Bool

    /// Prevents collapsing across incompatible UV chart seams and weights
    /// face-varying UV seam vertices.
    public var preserveUVSeams: Bool

    /// Prevents losing material partition separation and weights edges where
    /// adjacent triangles carry different ``TriangleData/materialIDs``.
    public var preserveMaterialBoundaries: Bool

    /// Upper byte budget for cached simplified GPU LOD buffers across all
    /// resident geometries. Original full-resolution buffers are never evicted
    /// by this limit.
    public var maxCacheBytes: Int

    /// Default adaptive LOD policy targeting `[2_000_000, 500_000, 100_000, 25_000]`
    /// triangles with `1.5 px` projected error tolerance and `15%` hysteresis.
    public static let `default` = MeshLODPolicy()

    /// Policy that disables background simplification and always renders
    /// original full-resolution meshes.
    public static let disabled = MeshLODPolicy(enabled: false)

    /// Creates a mesh LOD policy with sanitized numeric invariants.
    ///
    /// - Parameters:
    ///   - enabled: Whether interactive LOD generation and selection are active.
    ///   - minimumTrianglesForLOD: Minimum original triangle count to simplify.
    ///   - targetTriangleCounts: Candidate triangle budgets (sorted descending
    ///     and deduplicated automatically).
    ///   - maxScreenErrorPixels: Positive finite projected pixel error limit.
    ///   - targetPixelsPerTriangleEdge: Positive finite target edge length in
    ///     pixels.
    ///   - hysteresis: Deadband fraction clamped to `0...0.45`.
    ///   - hardEdgeAngleDegrees: Hard-edge angle threshold clamped to `1...179`.
    ///   - preserveBoundaries: Whether boundary edges are protected.
    ///   - preserveUVSeams: Whether UV seams are protected.
    ///   - preserveMaterialBoundaries: Whether material boundaries are protected.
    ///   - maxCacheBytes: Maximum GPU bytes reserved for simplified LOD buffers.
    public init(
        enabled: Bool = true,
        minimumTrianglesForLOD: Int = 50_000,
        targetTriangleCounts: [Int] = [2_000_000, 500_000, 100_000, 25_000],
        maxScreenErrorPixels: Float = 1.5,
        targetPixelsPerTriangleEdge: Float = 1.25,
        hysteresis: Float = 0.15,
        hardEdgeAngleDegrees: Float = 45,
        preserveBoundaries: Bool = true,
        preserveUVSeams: Bool = true,
        preserveMaterialBoundaries: Bool = true,
        maxCacheBytes: Int = 512 * 1024 * 1024
    ) {
        self.enabled = enabled
        self.minimumTrianglesForLOD = max(0, minimumTrianglesForLOD)
        self.targetTriangleCounts = Array(Set(targetTriangleCounts.filter { $0 >= 4 })).sorted(by: >)
        self.maxScreenErrorPixels = (maxScreenErrorPixels.isFinite && maxScreenErrorPixels > 0)
            ? maxScreenErrorPixels : 1.5
        self.targetPixelsPerTriangleEdge = (targetPixelsPerTriangleEdge.isFinite && targetPixelsPerTriangleEdge > 0)
            ? targetPixelsPerTriangleEdge : 1.25
        self.hysteresis = hysteresis.isFinite ? min(max(hysteresis, 0), 0.45) : 0.15
        self.hardEdgeAngleDegrees = hardEdgeAngleDegrees.isFinite
            ? min(max(hardEdgeAngleDegrees, 1), 179) : 45
        self.preserveBoundaries = preserveBoundaries
        self.preserveUVSeams = preserveUVSeams
        self.preserveMaterialBoundaries = preserveMaterialBoundaries
        self.maxCacheBytes = max(0, maxCacheBytes)
    }

    /// Returns descending target counts strictly below 85% of `originalTriangles`.
    func resolvedTargets(for originalTriangles: Int) -> [Int] {
        guard originalTriangles >= 4 else { return [] }
        let cutoff = Int(Double(originalTriangles) * 0.85)
        return targetTriangleCounts.filter { $0 >= 4 && $0 < cutoff }
    }
}
