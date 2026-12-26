import Foundation
import simd

/// Two-stage, off-main-actor triangle mesh simplifier supporting seam-,
/// boundary-, hard-edge-, and material-preserving decimation.
///
/// - **Stage A (spatial QEM clustering)** handles high-triangle inputs
///   (above ``Options/clusteringThreshold``, such as the 15.7M-triangle
///   TRELLIS.2 locomotive) using a flat open-addressed hash table,
///   per-cluster double-precision quadrics, boundary/material/UV chart
///   partitioning, and fold-over centroid fallback without allocating a
///   global edge dictionary.
/// - **Stage B (exact pass-based edge-collapse QEM)** handles inputs at or
///   below ``Options/clusteringThreshold`` and cascaded coarse levels,
///   enforcing the discrete link condition, winding/fold-over rejection,
///   boundary/material/UV-seam rules, and attribute interpolation.
///
/// Source ``TriangleData`` buffers are never mutated, and omitted (`nil`)
/// optional attributes are never synthesized. Both entry points run
/// `@concurrent` and check `Task.checkCancellation()` throughout.
public enum MeshSimplifier {
    /// Tunable parameters controlling feature preservation and stage selection.
    public struct Options: Equatable, Sendable {
        /// Dihedral angle threshold in degrees (`1...179`) above which shared
        /// edges are weighted as hard creases.
        public var hardEdgeAngleDegrees: Float
        /// Protects open boundary and non-manifold edges from collapsing inward
        /// or opening holes.
        public var preserveBoundaries: Bool
        /// Separates incompatible UV chart seams during clustering and blocks
        /// cross-seam collapses in edge-collapse QEM.
        public var preserveUVSeams: Bool
        /// Keeps material boundaries welded while separating distinct interior
        /// material clusters and preserving per-triangle ``TriangleData/materialIDs``.
        public var preserveMaterialBoundaries: Bool
        /// Triangle count above which Stage A spatial QEM clustering runs
        /// before falling back to Stage B edge-collapse QEM.
        public var clusteringThreshold: Int
        /// Weight multiplier applied to perpendicular boundary constraint planes.
        public var boundaryWeight: Float
        /// Weight multiplier applied to hard-edge and seam constraint planes.
        public var creaseWeight: Float
        /// Penalty multiplier applied to vertex color/UV/PBR differences during
        /// edge-collapse scoring.
        public var attributeWeight: Float

        /// Creates simplification options.
        public init(
            hardEdgeAngleDegrees: Float = 45,
            preserveBoundaries: Bool = true,
            preserveUVSeams: Bool = true,
            preserveMaterialBoundaries: Bool = true,
            clusteringThreshold: Int = 600_000,
            boundaryWeight: Float = 100,
            creaseWeight: Float = 25,
            attributeWeight: Float = 0.05
        ) {
            self.hardEdgeAngleDegrees = hardEdgeAngleDegrees.isFinite
                ? min(max(hardEdgeAngleDegrees, 1), 179) : 45
            self.preserveBoundaries = preserveBoundaries
            self.preserveUVSeams = preserveUVSeams
            self.preserveMaterialBoundaries = preserveMaterialBoundaries
            self.clusteringThreshold = max(0, clusteringThreshold)
            self.boundaryWeight = (boundaryWeight.isFinite && boundaryWeight >= 0) ? boundaryWeight : 100
            self.creaseWeight = (creaseWeight.isFinite && creaseWeight >= 0) ? creaseWeight : 25
            self.attributeWeight = (attributeWeight.isFinite && attributeWeight >= 0) ? attributeWeight : 0.05
        }

        /// Builds simplification options matching a ``MeshLODPolicy``.
        public init(policy: MeshLODPolicy) {
            self.init(
                hardEdgeAngleDegrees: policy.hardEdgeAngleDegrees,
                preserveBoundaries: policy.preserveBoundaries,
                preserveUVSeams: policy.preserveUVSeams,
                preserveMaterialBoundaries: policy.preserveMaterialBoundaries
            )
        }
    }

    /// One validated simplified mesh representation and its measured local error.
    public struct Level: Sendable {
        /// Validated simplified geometry and preserved optional attributes.
        public let data: TriangleData
        /// Requested triangle budget that produced this level.
        public let targetTriangleCount: Int
        /// Estimated object-space geometric deviation from the original mesh.
        public let geometricError: Float
        /// Wall-clock duration in seconds spent building this level.
        public let buildDurationSeconds: Double

        /// Creates a level descriptor.
        public init(data: TriangleData, targetTriangleCount: Int, geometricError: Float, buildDurationSeconds: Double) {
            self.data = data
            self.targetTriangleCount = targetTriangleCount
            self.geometricError = geometricError
            self.buildDurationSeconds = buildDurationSeconds
        }
    }

    /// Cascaded sequence of simplified LOD levels derived from one source mesh.
    public struct Chain: Sendable {
        /// Triangle count of the unmodified full-resolution source mesh.
        public let originalTriangleCount: Int
        /// Simplified levels ordered from finest to coarsest with monotonically
        /// non-decreasing ``Level/geometricError``.
        public let levels: [Level]
        /// Combined CPU byte estimate across all simplified levels.
        public let totalByteSize: Int

        /// Creates a LOD chain descriptor.
        public init(originalTriangleCount: Int, levels: [Level]) {
            self.originalTriangleCount = originalTriangleCount
            self.levels = levels
            self.totalByteSize = levels.reduce(0) { $0 + $1.data.estimatedByteSize }
        }
    }

    /// Simplifies `source` toward `targetTriangleCount` off the caller's actor.
    ///
    /// - Parameters:
    ///   - source: Immutable validated source triangle mesh.
    ///   - targetTriangleCount: Desired triangle budget (clamped to at least 4).
    ///   - options: Feature preservation and stage-selection parameters.
    /// - Returns: A validated simplified ``Level`` with measured object-space
    ///   geometric error.
    /// - Throws: `CancellationError` if the task is cancelled, or
    ///   ``GaussianRenderer/Failure`` if validation or allocation fails.
    @concurrent public static func simplify(
        _ source: TriangleData,
        targetTriangleCount: Int,
        options: Options = .init()
    ) async throws -> Level {
        try Task.checkCancellation()
        let start = CFAbsoluteTimeGetCurrent()
        let target = max(4, targetTriangleCount)
        if source.triangleCount <= target {
            return Level(
                data: source,
                targetTriangleCount: target,
                geometricError: 0,
                buildDurationSeconds: CFAbsoluteTimeGetCurrent() - start
            )
        }
        let result: (data: TriangleData, error: Float)
        if source.triangleCount > options.clusteringThreshold
            && target < Int(Double(source.triangleCount) * 0.85) {
            result = try clusterSimplify(source, targetTriangles: target, options: options)
        } else {
            result = try edgeCollapseSimplify(source, targetTriangles: target, options: options)
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        return Level(
            data: result.data,
            targetTriangleCount: target,
            geometricError: result.error,
            buildDurationSeconds: elapsed
        )
    }

    /// Builds a cascaded LOD chain for `source` following `policy`.
    ///
    /// Levels are generated sequentially from finest to coarsest so each step
    /// reuses the prior decimated mesh, keeping total build time low on
    /// multi-million-triangle inputs. Geometric error is clamped to be
    /// monotonically non-decreasing across coarser levels.
    ///
    /// - Parameters:
    ///   - source: Immutable full-resolution source mesh.
    ///   - policy: LOD target counts and feature-preservation policy.
    /// - Returns: A ``Chain`` whose ``Chain/levels`` may be empty when LOD is
    ///   disabled or `source` is below ``MeshLODPolicy/minimumTrianglesForLOD``.
    /// - Throws: `CancellationError` if cancelled, or
    ///   ``GaussianRenderer/Failure`` on invalid geometry.
    @concurrent public static func buildLODChain(
        for source: TriangleData,
        policy: MeshLODPolicy = .default
    ) async throws -> Chain {
        try Task.checkCancellation()
        guard policy.enabled, source.triangleCount >= policy.minimumTrianglesForLOD else {
            return Chain(originalTriangleCount: source.triangleCount, levels: [])
        }
        let targets = policy.resolvedTargets(for: source.triangleCount)
        guard !targets.isEmpty else {
            return Chain(originalTriangleCount: source.triangleCount, levels: [])
        }
        let options = Options(policy: policy)
        var current = source
        var levels: [Level] = []
        levels.reserveCapacity(targets.count)
        var maxError: Float = 0
        for target in targets {
            try Task.checkCancellation()
            let cutoff = Int(Double(current.triangleCount) * 0.90)
            guard target < cutoff else { continue }
            let raw = try await simplify(current, targetTriangleCount: target, options: options)
            guard raw.data.triangleCount < current.triangleCount else { continue }
            // Triangle-inequality bound across unweighted per-step deviations.
            let cumulativeError = maxError + raw.geometricError
            maxError = cumulativeError
            let level = Level(
                data: raw.data,
                targetTriangleCount: target,
                geometricError: cumulativeError,
                buildDurationSeconds: raw.buildDurationSeconds
            )
            levels.append(level)
            current = raw.data
        }
        return Chain(originalTriangleCount: source.triangleCount, levels: levels)
    }

    // MARK: - Shared Helpers

    private static let cancelInterval = 16_384
    private static let materialUnseen: UInt32 = 0xFFFF_FFFF
    private static let materialSeam: UInt32 = 0xFFFF_FFFE

    private static let flagBoundary: UInt8 = 1 << 0
    private static let flagMatSeam: UInt8 = 1 << 1
    private static let flagUVSeam: UInt8 = 1 << 2
    private static let flagHardEdge: UInt8 = 1 << 3
    private static let flagCorner: UInt8 = 1 << 4

    @inline(__always)
    private static func splitMix64(_ x: UInt64) -> UInt64 {
        var z = x &+ 0x9E37_79B9_7F4A_7C15
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    @inline(__always)
    private static func edgeHash(_ a: UInt32, _ b: UInt32) -> UInt64 {
        splitMix64((UInt64(a) << 32) | UInt64(b))
    }

    @inline(__always)
    private static func loadVec3(_ bytes: UnsafeRawBufferPointer, vertex: Int) -> SIMD3<Float> {
        let off = vertex * 12
        return SIMD3(
            bytes.loadUnaligned(fromByteOffset: off, as: Float.self),
            bytes.loadUnaligned(fromByteOffset: off + 4, as: Float.self),
            bytes.loadUnaligned(fromByteOffset: off + 8, as: Float.self)
        )
    }

    @inline(__always)
    private static func loadVec3D(_ bytes: UnsafeRawBufferPointer, vertex: Int) -> SIMD3<Double> {
        let p = loadVec3(bytes, vertex: vertex)
        return SIMD3(Double(p.x), Double(p.y), Double(p.z))
    }

    @inline(__always)
    private static func loadVec2(_ bytes: UnsafeRawBufferPointer, index: Int) -> SIMD2<Float> {
        let off = index * 8
        return SIMD2(
            bytes.loadUnaligned(fromByteOffset: off, as: Float.self),
            bytes.loadUnaligned(fromByteOffset: off + 4, as: Float.self)
        )
    }

    @inline(__always)
    private static func loadVec4(_ bytes: UnsafeRawBufferPointer, vertex: Int) -> SIMD4<Float> {
        let off = vertex * 16
        return SIMD4(
            bytes.loadUnaligned(fromByteOffset: off, as: Float.self),
            bytes.loadUnaligned(fromByteOffset: off + 4, as: Float.self),
            bytes.loadUnaligned(fromByteOffset: off + 8, as: Float.self),
            bytes.loadUnaligned(fromByteOffset: off + 12, as: Float.self)
        )
    }

    @inline(__always)
    private static func loadTri(_ bytes: UnsafeRawBufferPointer, tri: Int) -> (UInt32, UInt32, UInt32) {
        let off = tri * 12
        return (
            bytes.loadUnaligned(fromByteOffset: off, as: UInt32.self),
            bytes.loadUnaligned(fromByteOffset: off + 4, as: UInt32.self),
            bytes.loadUnaligned(fromByteOffset: off + 8, as: UInt32.self)
        )
    }

    @inline(__always)
    private static func packFloatData(_ values: [Float]) -> Data {
        values.withUnsafeBytes { Data($0) }
    }

    @inline(__always)
    private static func packUInt32Data(_ values: [UInt32]) -> Data {
        values.withUnsafeBytes { Data($0) }
    }

    /// Symmetric 4x4 Garland-Heckbert quadric stored in 10 Doubles (80 bytes).
    private struct Quadric {
        var a00: Double = 0, a01: Double = 0, a02: Double = 0, a03: Double = 0
        var a11: Double = 0, a12: Double = 0, a13: Double = 0
        var a22: Double = 0, a23: Double = 0
        var a33: Double = 0

        mutating func addPlane(normal n: SIMD3<Double>, point p: SIMD3<Double>, weight w: Double) {
            guard w > 0, w.isFinite else { return }
            let d = -simd_dot(n, p)
            a00 += w * n.x * n.x
            a01 += w * n.x * n.y
            a02 += w * n.x * n.z
            a03 += w * n.x * d
            a11 += w * n.y * n.y
            a12 += w * n.y * n.z
            a13 += w * n.y * d
            a22 += w * n.z * n.z
            a23 += w * n.z * d
            a33 += w * d * d
        }

        static func + (lhs: Quadric, rhs: Quadric) -> Quadric {
            Quadric(
                a00: lhs.a00 + rhs.a00, a01: lhs.a01 + rhs.a01, a02: lhs.a02 + rhs.a02, a03: lhs.a03 + rhs.a03,
                a11: lhs.a11 + rhs.a11, a12: lhs.a12 + rhs.a12, a13: lhs.a13 + rhs.a13,
                a22: lhs.a22 + rhs.a22, a23: lhs.a23 + rhs.a23,
                a33: lhs.a33 + rhs.a33
            )
        }

        mutating func formUnion(_ other: Quadric) {
            a00 += other.a00; a01 += other.a01; a02 += other.a02; a03 += other.a03
            a11 += other.a11; a12 += other.a12; a13 += other.a13
            a22 += other.a22; a23 += other.a23
            a33 += other.a33
        }

        func evaluate(_ p: SIMD3<Double>) -> Double {
            let e = a00 * p.x * p.x + 2 * a01 * p.x * p.y + 2 * a02 * p.x * p.z + 2 * a03 * p.x
                  + a11 * p.y * p.y + 2 * a12 * p.y * p.z + 2 * a13 * p.y
                  + a22 * p.z * p.z + 2 * a23 * p.z
                  + a33
            return max(0, e)
        }

        func optimalPosition(
            fallback: SIMD3<Double>,
            clampMin: SIMD3<Double>,
            clampMax: SIMD3<Double>,
            regularization: Double = 1e-6
        ) -> SIMD3<Double> {
            let scale = max(a00 + a11 + a22, 1.0)
            let reg = regularization * scale
            let m00 = a00 + reg, m01 = a01,       m02 = a02
            let m11 = a11 + reg, m12 = a12
            let m22 = a22 + reg
            let b0 = -(a03 - reg * fallback.x)
            let b1 = -(a13 - reg * fallback.y)
            let b2 = -(a23 - reg * fallback.z)

            let c00 = m11 * m22 - m12 * m12
            let c01 = m02 * m12 - m01 * m22
            let c02 = m01 * m12 - m02 * m11
            let det = m00 * c00 + m01 * c01 + m02 * c02
            guard abs(det) > 1e-18 * scale * scale * scale else { return fallback }
            let invDet = 1.0 / det
            let c11 = m00 * m22 - m02 * m02
            let c12 = m01 * m02 - m00 * m12
            let c22 = m00 * m11 - m01 * m01
            let solved = SIMD3(
                (c00 * b0 + c01 * b1 + c02 * b2) * invDet,
                (c01 * b0 + c11 * b1 + c12 * b2) * invDet,
                (c02 * b0 + c12 * b1 + c22 * b2) * invDet
            )
            guard solved.x.isFinite, solved.y.isFinite, solved.z.isFinite else { return fallback }
            let clamped = simd_clamp(solved, clampMin, clampMax)
            return evaluate(clamped) <= evaluate(fallback) ? clamped : fallback
        }
    }

    /// Flat open-addressed hash table mapping `(gridPack, partitionTag)` -> `clusterID`.
    private struct ClusterHashTable {
        private var keysGrid: [UInt64]
        private var keysTag: [UInt32]
        private var values: [Int32]
        private var mask: Int
        private(set) var count: Int = 0

        init(capacityPowerOfTwo capacity: Int) {
            let size = max(1024, capacity)
            keysGrid = [UInt64](repeating: 0, count: size)
            keysTag = [UInt32](repeating: 0, count: size)
            values = [Int32](repeating: -1, count: size)
            mask = size - 1
        }

        mutating func findOrInsert(grid: UInt64, tag: UInt32, newValue: () -> Int32) -> (Int32, Bool) {
            if (count + 1) * 10 >= (mask + 1) * 7 {
                grow()
            }
            var slot = Int(truncatingIfNeeded: splitMix64(grid ^ (UInt64(tag) &* 0x9E37_79B1))) & mask
            while true {
                let existing = values[slot]
                if existing == -1 {
                    let id = newValue()
                    keysGrid[slot] = grid
                    keysTag[slot] = tag
                    values[slot] = id
                    count += 1
                    return (id, true)
                }
                if keysGrid[slot] == grid && keysTag[slot] == tag {
                    return (existing, false)
                }
                slot = (slot + 1) & mask
            }
        }

        private mutating func grow() {
            let newSize = (mask + 1) * 2
            var newGrid = [UInt64](repeating: 0, count: newSize)
            var newTag = [UInt32](repeating: 0, count: newSize)
            var newValues = [Int32](repeating: -1, count: newSize)
            let newMask = newSize - 1
            for i in 0..<(mask + 1) {
                let v = values[i]
                guard v != -1 else { continue }
                let g = keysGrid[i]
                let t = keysTag[i]
                var slot = Int(truncatingIfNeeded: splitMix64(g ^ (UInt64(t) &* 0x9E37_79B1))) & newMask
                while newValues[slot] != -1 { slot = (slot + 1) & newMask }
                newGrid[slot] = g
                newTag[slot] = t
                newValues[slot] = v
            }
            keysGrid = newGrid
            keysTag = newTag
            values = newValues
            mask = newMask
        }
    }

    // MARK: - Stage A: Seam/Boundary-Aware QEM Spatial Clustering

    private static func clusterSimplify(
        _ source: TriangleData,
        targetTriangles: Int,
        options: Options
    ) throws -> (data: TriangleData, error: Float) {
        let vCount = source.vertexCount
        let fCount = source.triangleCount
        let cosHard = cos(Double(options.hardEdgeAngleDegrees) * .pi / 180.0)

        // Pass 1: tight AABB and sampled total surface area.
        var minP = SIMD3<Double>(repeating: .infinity)
        var maxP = -minP
        source.positions.withUnsafeBytes { pBytes in
            for v in 0..<vCount {
                let p = loadVec3D(pBytes, vertex: v)
                minP = simd_min(minP, p)
                maxP = simd_max(maxP, p)
            }
        }
        let extent = simd_max(maxP - minP, SIMD3<Double>(repeating: 1e-6))
        let maxAxis = max(extent.x, max(extent.y, extent.z))

        let sampleStride = max(1, fCount / 65_536)
        var sampleArea = 0.0
        var sampleCount = 0
        source.positions.withUnsafeBytes { pBytes in
            source.indices.withUnsafeBytes { iBytes in
                var f = 0
                while f < fCount {
                    let (i0, i1, i2) = loadTri(iBytes, tri: f)
                    let p0 = loadVec3D(pBytes, vertex: Int(i0))
                    let p1 = loadVec3D(pBytes, vertex: Int(i1))
                    let p2 = loadVec3D(pBytes, vertex: Int(i2))
                    sampleArea += 0.5 * simd_length(simd_cross(p1 - p0, p2 - p0))
                    sampleCount += 1
                    f += sampleStride
                }
            }
        }
        let totalArea = max(sampleArea * (Double(fCount) / Double(max(1, sampleCount))), 1e-12)
        // Each grid cell of size h yields roughly one cluster (~2 triangles per cluster).
        let initialCell = max(maxAxis / 1_000_000.0, sqrt(2.0 * totalArea / Double(targetTriangles)))

        // Pass 2: O(F) topology, material, UV seam, and hard-edge classification.
        // Scope each temporary array inside `do` so memory is freed before the next pass.
        var vertexFlags = [UInt8](repeating: 0, count: vCount)
        if options.preserveBoundaries {
            try {
                var edgeBalance = [Int64](repeating: 0, count: vCount)
                try source.indices.withUnsafeBytes { iBytes in
                    for f in 0..<fCount {
                        if f & (cancelInterval - 1) == 0 { try Task.checkCancellation() }
                        let (a, b, c) = loadTri(iBytes, tri: f)
                        if a == b || b == c || c == a { continue }
                        let edges: [(UInt32, UInt32)] = [(a, b), (b, c), (c, a)]
                        for (u, v) in edges {
                            let lo = min(u, v), hi = max(u, v)
                            let h = Int64(bitPattern: edgeHash(lo, hi))
                            if u < v {
                                edgeBalance[Int(u)] &+= h
                                edgeBalance[Int(v)] &-= h
                            } else {
                                edgeBalance[Int(u)] &-= h
                                edgeBalance[Int(v)] &+= h
                            }
                        }
                    }
                }
                for v in 0..<vCount where edgeBalance[v] != 0 {
                    vertexFlags[v] |= flagBoundary
                }
            }()
        }

        var vertMaterial: [UInt32]? = nil
        if options.preserveMaterialBoundaries, let matData = source.materialIDs {
            var mats = [UInt32](repeating: materialUnseen, count: vCount)
            try source.indices.withUnsafeBytes { iBytes in
                try matData.withUnsafeBytes { mBytes in
                    for f in 0..<fCount {
                        if f & (cancelInterval - 1) == 0 { try Task.checkCancellation() }
                        let m = mBytes.loadUnaligned(fromByteOffset: f * 4, as: UInt32.self)
                        let (a, b, c) = loadTri(iBytes, tri: f)
                        for idx in [Int(a), Int(b), Int(c)] {
                            let prev = mats[idx]
                            if prev == materialUnseen { mats[idx] = m }
                            else if prev != m { mats[idx] = materialSeam }
                        }
                    }
                }
            }
            for v in 0..<vCount where mats[v] == materialSeam {
                vertexFlags[v] |= flagMatSeam
            }
            vertMaterial = mats
        }

        if options.preserveUVSeams, case .faceVarying(let uvData) = source.uvs {
            try {
                var firstU = [Float](repeating: .nan, count: vCount)
                var firstV = [Float](repeating: .nan, count: vCount)
                try source.indices.withUnsafeBytes { iBytes in
                    try uvData.withUnsafeBytes { uBytes in
                        for f in 0..<fCount {
                            if f & (cancelInterval - 1) == 0 { try Task.checkCancellation() }
                            let (a, b, c) = loadTri(iBytes, tri: f)
                            let ids = [Int(a), Int(b), Int(c)]
                            for corner in 0..<3 {
                                let uv = loadVec2(uBytes, index: f * 3 + corner)
                                let v = ids[corner]
                                if firstU[v].isNaN {
                                    firstU[v] = uv.x
                                    firstV[v] = uv.y
                                } else if abs(firstU[v] - uv.x) > 1e-4 || abs(firstV[v] - uv.y) > 1e-4 {
                                    vertexFlags[v] |= flagUVSeam
                                }
                            }
                        }
                    }
                }
            }()
        }

        // Hard-edge flagging: use supplied normals when available (O(F), zero extra memory).
        if let nData = source.normals {
            try source.positions.withUnsafeBytes { pBytes in
                try source.indices.withUnsafeBytes { iBytes in
                    try nData.withUnsafeBytes { nBytes in
                        for f in 0..<fCount {
                            if f & (cancelInterval - 1) == 0 { try Task.checkCancellation() }
                            let (a, b, c) = loadTri(iBytes, tri: f)
                            let p0 = loadVec3D(pBytes, vertex: Int(a))
                            let p1 = loadVec3D(pBytes, vertex: Int(b))
                            let p2 = loadVec3D(pBytes, vertex: Int(c))
                            let cr = simd_cross(p1 - p0, p2 - p0)
                            let len = simd_length(cr)
                            guard len > 1e-18 else { continue }
                            let fn = cr / len
                            for idx in [Int(a), Int(b), Int(c)] {
                                let vn = loadVec3D(nBytes, vertex: idx)
                                if simd_dot(fn, vn) < cosHard {
                                    vertexFlags[idx] |= flagHardEdge
                                }
                            }
                        }
                    }
                }
            }
        } else {
            try {
                var avgN = [SIMD3<Float>](repeating: .zero, count: vCount)
                try source.positions.withUnsafeBytes { pBytes in
                    try source.indices.withUnsafeBytes { iBytes in
                        for f in 0..<fCount {
                            if f & (cancelInterval - 1) == 0 { try Task.checkCancellation() }
                            let (a, b, c) = loadTri(iBytes, tri: f)
                            let p0 = loadVec3D(pBytes, vertex: Int(a))
                            let p1 = loadVec3D(pBytes, vertex: Int(b))
                            let p2 = loadVec3D(pBytes, vertex: Int(c))
                            let cr = simd_cross(p1 - p0, p2 - p0)
                            let nf = SIMD3(Float(cr.x), Float(cr.y), Float(cr.z))
                            avgN[Int(a)] += nf
                            avgN[Int(b)] += nf
                            avgN[Int(c)] += nf
                        }
                        for f in 0..<fCount {
                            if f & (cancelInterval - 1) == 0 { try Task.checkCancellation() }
                            let (a, b, c) = loadTri(iBytes, tri: f)
                            let p0 = loadVec3D(pBytes, vertex: Int(a))
                            let p1 = loadVec3D(pBytes, vertex: Int(b))
                            let p2 = loadVec3D(pBytes, vertex: Int(c))
                            let cr = simd_cross(p1 - p0, p2 - p0)
                            let len = simd_length(cr)
                            guard len > 1e-18 else { continue }
                            let fn = cr / len
                            for idx in [Int(a), Int(b), Int(c)] {
                                let an = avgN[idx]
                                let al = simd_length(an)
                                guard al > 1e-12 else { continue }
                                let vn = SIMD3<Double>(Double(an.x / al), Double(an.y / al), Double(an.z / al))
                                if simd_dot(fn, vn) < cosHard {
                                    vertexFlags[idx] |= flagHardEdge
                                }
                            }
                        }
                    }
                }
            }()
        }

        // Run clustering with at most one refinement iteration to land near target.
        var cellSize = initialCell
        var bestResult: (data: TriangleData, error: Float)? = nil
        for attempt in 0..<2 {
            try Task.checkCancellation()
            let built = try buildClusteredMesh(
                source: source,
                minP: minP,
                maxAxis: maxAxis,
                cellSize: cellSize,
                vertexFlags: vertexFlags,
                vertMaterial: vertMaterial,
                options: options
            )
            bestResult = built
            let actual = built.data.triangleCount
            if attempt == 0, actual > 0, (Double(actual) > Double(targetTriangles) * 1.35
                || Double(actual) < Double(targetTriangles) * 0.60) {
                let ratio = sqrt(Double(actual) / Double(targetTriangles))
                cellSize = max(maxAxis / 1_000_000.0, cellSize * min(max(ratio, 0.35), 3.0))
                continue
            }
            break
        }
        return bestResult!
    }

    private static func buildClusteredMesh(
        source: TriangleData,
        minP: SIMD3<Double>,
        maxAxis: Double,
        cellSize: Double,
        vertexFlags: [UInt8],
        vertMaterial: [UInt32]?,
        options: Options
    ) throws -> (data: TriangleData, error: Float) {
        let vCount = source.vertexCount
        let fCount = source.triangleCount
        let invCell = 1.0 / max(cellSize, maxAxis / 1_000_000.0)
        let vertexUVData: Data? = {
            if case .vertex(let d) = source.uvs { return d }
            return nil
        }()
        let hasVertexUVs = vertexUVData != nil && options.preserveUVSeams

        let expectedClusters = max(1024, min(vCount, Int(Double(fCount) * 0.25) + 1024))
        var hashCap = 1024
        while hashCap < expectedClusters * 2 { hashCap *= 2 }
        var table = ClusterHashTable(capacityPowerOfTwo: hashCap)
        var vertexToCluster = [Int32](repeating: 0, count: vCount)

        // Cluster accumulators (grown dynamically with reserveCapacity).
        var clusterSumPos: [SIMD3<Double>] = []
        var clusterCount: [Int32] = []
        var clusterMin: [SIMD3<Double>] = []
        var clusterMax: [SIMD3<Double>] = []
        var clusterRepUV: [SIMD2<Float>] = []
        clusterSumPos.reserveCapacity(expectedClusters)
        clusterCount.reserveCapacity(expectedClusters)
        clusterMin.reserveCapacity(expectedClusters)
        clusterMax.reserveCapacity(expectedClusters)
        if hasVertexUVs { clusterRepUV.reserveCapacity(expectedClusters) }

        try source.positions.withUnsafeBytes { pBytes in
            let uvBlock: (UnsafeRawBufferPointer?) -> Void = { uBytes in
                for v in 0..<vCount {
                    if v & (cancelInterval - 1) == 0 {
                        if Task.isCancelled { return }
                    }
                    let p = loadVec3D(pBytes, vertex: v)
                    let rel = (p - minP) * invCell
                    let gx = UInt64(min(max(Int(floor(rel.x)), 0), 0xF_FFFF))
                    let gy = UInt64(min(max(Int(floor(rel.y)), 0), 0xF_FFFF))
                    let gz = UInt64(min(max(Int(floor(rel.z)), 0), 0xF_FFFF))
                    let grid = gx | (gy << 20) | (gz << 40)

                    var baseTag: UInt32 = 0
                    if let mats = vertMaterial {
                        let m = mats[v]
                        if m == materialSeam {
                            baseTag |= 0x00FF_FFFF
                        } else if m != materialUnseen {
                            baseTag |= (m & 0x00FF_FFFE)
                        }
                    }
                    if options.preserveBoundaries && (vertexFlags[v] & flagBoundary) != 0 {
                        baseTag |= (1 << 24)
                    }

                    let uvVal: SIMD2<Float> = (hasVertexUVs && uBytes != nil)
                        ? loadVec2(uBytes!, index: v) : .zero
                    var chosen: Int32 = 0
                    for bucket in 0..<4 {
                        let tag = baseTag ^ (UInt32(bucket) << 25)
                        let (cid, inserted) = table.findOrInsert(grid: grid, tag: tag) {
                            let id = Int32(clusterSumPos.count)
                            clusterSumPos.append(p)
                            clusterCount.append(1)
                            clusterMin.append(p)
                            clusterMax.append(p)
                            if hasVertexUVs { clusterRepUV.append(uvVal) }
                            return id
                        }
                        if inserted {
                            chosen = cid
                            break
                        }
                        let ci = Int(cid)
                        if !hasVertexUVs
                            || (abs(clusterRepUV[ci].x - uvVal.x) <= 0.1 && abs(clusterRepUV[ci].y - uvVal.y) <= 0.1)
                            || bucket == 3 {
                            clusterSumPos[ci] += p
                            clusterCount[ci] &+= 1
                            clusterMin[ci] = simd_min(clusterMin[ci], p)
                            clusterMax[ci] = simd_max(clusterMax[ci], p)
                            chosen = cid
                            break
                        }
                    }
                    vertexToCluster[v] = chosen
                }
            }
            if let uvD = vertexUVData {
                uvD.withUnsafeBytes { uvBlock($0) }
            } else {
                uvBlock(nil)
            }
            try Task.checkCancellation()
        }

        let cCount = clusterSumPos.count
        var clusterQuadrics = [Quadric](repeating: Quadric(), count: cCount)
        var clusterWeight = [Double](repeating: 0, count: cCount)
        var clusterWCentroid = [SIMD3<Double>](repeating: .zero, count: cCount)

        // Accumulate plane quadrics and boundary/crease planes directly into clusters.
        var survivingTris: [UInt32] = []
        var survivingMat: [UInt32]? = source.materialIDs != nil ? [] : nil
        var survivingCornerUV: [Float]? = nil
        if case .faceVarying = source.uvs { survivingCornerUV = [] }
        survivingTris.reserveCapacity(min(fCount * 3, cCount * 6))

        let bWeight = Double(options.boundaryWeight)
        let cWeight = Double(options.creaseWeight)
        let faceUVData: Data? = {
            if case .faceVarying(let d) = source.uvs { return d }
            return nil
        }()
        let runTrianglePass: (UnsafeRawBufferPointer, UnsafeRawBufferPointer, UnsafeRawBufferPointer?, UnsafeRawBufferPointer?) throws -> Void = { pBytes, iBytes, mBytes, uBytes in
            for f in 0..<fCount {
                if f & (cancelInterval - 1) == 0 { try Task.checkCancellation() }
                let (i0, i1, i2) = loadTri(iBytes, tri: f)
                let v0 = Int(i0), v1 = Int(i1), v2 = Int(i2)
                let c0 = Int(vertexToCluster[v0])
                let c1 = Int(vertexToCluster[v1])
                let c2 = Int(vertexToCluster[v2])
                let p0 = loadVec3D(pBytes, vertex: v0)
                let p1 = loadVec3D(pBytes, vertex: v1)
                let p2 = loadVec3D(pBytes, vertex: v2)
                let cr = simd_cross(p1 - p0, p2 - p0)
                let len2 = simd_length(cr)
                if len2 > 1e-18 {
                    let area = 0.5 * len2
                    let fn = cr / len2
                    let w0 = area * (1.0 + (((vertexFlags[v0] & flagHardEdge) != 0) ? cWeight : 0.0))
                    let w1 = area * (1.0 + (((vertexFlags[v1] & flagHardEdge) != 0) ? cWeight : 0.0))
                    let w2 = area * (1.0 + (((vertexFlags[v2] & flagHardEdge) != 0) ? cWeight : 0.0))
                    clusterQuadrics[c0].addPlane(normal: fn, point: p0, weight: w0)
                    clusterQuadrics[c1].addPlane(normal: fn, point: p1, weight: w1)
                    clusterQuadrics[c2].addPlane(normal: fn, point: p2, weight: w2)
                    clusterWeight[c0] += area; clusterWCentroid[c0] += p0 * area
                    clusterWeight[c1] += area; clusterWCentroid[c1] += p1 * area
                    clusterWeight[c2] += area; clusterWCentroid[c2] += p2 * area

                    // Add perpendicular boundary/seam planes so open edges and creases stay locked.
                    if options.preserveBoundaries || options.preserveMaterialBoundaries || options.preserveUVSeams {
                        let pairs: [(Int, Int, SIMD3<Double>, SIMD3<Double>)] = [
                            (v0, v1, p0, p1), (v1, v2, p1, p2), (v2, v0, p2, p0)
                        ]
                        for (a, b, pa, pb) in pairs {
                            let fa = vertexFlags[a], fb = vertexFlags[b]
                            let isB = options.preserveBoundaries && ((fa & flagBoundary) != 0 && (fb & flagBoundary) != 0)
                            let isS = (options.preserveMaterialBoundaries && ((fa & flagMatSeam) != 0 && (fb & flagMatSeam) != 0))
                                || (options.preserveUVSeams && ((fa & flagUVSeam) != 0 && (fb & flagUVSeam) != 0))
                            if isB || isS {
                                let edge = pb - pa
                                let edgeLen = simd_length(edge)
                                guard edgeLen > 1e-12 else { continue }
                                let perp = simd_cross(edge / edgeLen, fn)
                                let plen = simd_length(perp)
                                guard plen > 1e-12 else { continue }
                                let pn = perp / plen
                                let pw = edgeLen * edgeLen * (isB ? bWeight : cWeight)
                                clusterQuadrics[Int(vertexToCluster[a])].addPlane(normal: pn, point: pa, weight: pw)
                                clusterQuadrics[Int(vertexToCluster[b])].addPlane(normal: pn, point: pb, weight: pw)
                            }
                        }
                    }
                }

                if c0 != c1 && c1 != c2 && c0 != c2 {
                    survivingTris.append(UInt32(c0))
                    survivingTris.append(UInt32(c1))
                    survivingTris.append(UInt32(c2))
                    if let mBytes {
                        survivingMat!.append(mBytes.loadUnaligned(fromByteOffset: f * 4, as: UInt32.self))
                    }
                    if let uBytes {
                        for corner in 0..<3 {
                            let uv = loadVec2(uBytes, index: f * 3 + corner)
                            survivingCornerUV!.append(uv.x)
                            survivingCornerUV!.append(uv.y)
                        }
                    }
                }
            }
        }
        try source.positions.withUnsafeBytes { pBytes in
            try source.indices.withUnsafeBytes { iBytes in
                if let matData = source.materialIDs {
                    try matData.withUnsafeBytes { mBytes in
                        if let fuv = faceUVData {
                            try fuv.withUnsafeBytes { uBytes in try runTrianglePass(pBytes, iBytes, mBytes, uBytes) }
                        } else {
                            try runTrianglePass(pBytes, iBytes, mBytes, nil)
                        }
                    }
                } else if let fuv = faceUVData {
                    try fuv.withUnsafeBytes { uBytes in try runTrianglePass(pBytes, iBytes, nil, uBytes) }
                } else {
                    try runTrianglePass(pBytes, iBytes, nil, nil)
                }
            }
        }

        // Solve optimal QEM position per cluster, clamped to cluster AABB.
        var centroids = [SIMD3<Double>](repeating: .zero, count: cCount)
        var solvedPos = [SIMD3<Double>](repeating: .zero, count: cCount)
        for c in 0..<cCount {
            let fallback: SIMD3<Double>
            if clusterWeight[c] > 1e-18 {
                fallback = clusterWCentroid[c] / clusterWeight[c]
            } else {
                fallback = clusterSumPos[c] / Double(max(1, Int(clusterCount[c])))
            }
            centroids[c] = fallback
            solvedPos[c] = clusterQuadrics[c].optimalPosition(
                fallback: fallback,
                clampMin: clusterMin[c],
                clampMax: clusterMax[c]
            )
        }

        // Check winding on surviving triangles; snap flipping clusters to convex centroid.
        var snap = [Bool](repeating: false, count: cCount)
        let outTriCount = survivingTris.count / 3
        if outTriCount > 0 {
            source.positions.withUnsafeBytes { pBytes in
                source.indices.withUnsafeBytes { iBytes in
                    for f in 0..<fCount {
                        let (i0, i1, i2) = loadTri(iBytes, tri: f)
                        let c0 = Int(vertexToCluster[Int(i0)])
                        let c1 = Int(vertexToCluster[Int(i1)])
                        let c2 = Int(vertexToCluster[Int(i2)])
                        guard c0 != c1 && c1 != c2 && c0 != c2 else { continue }
                        let p0 = loadVec3D(pBytes, vertex: Int(i0))
                        let p1 = loadVec3D(pBytes, vertex: Int(i1))
                        let p2 = loadVec3D(pBytes, vertex: Int(i2))
                        let origN = simd_cross(p1 - p0, p2 - p0)
                        let newN = simd_cross(solvedPos[c1] - solvedPos[c0], solvedPos[c2] - solvedPos[c0])
                        if simd_dot(origN, newN) < 0 {
                            snap[c0] = true; snap[c1] = true; snap[c2] = true
                        }
                    }
                }
            }
            for c in 0..<cCount where snap[c] {
                solvedPos[c] = centroids[c]
            }
        }

        // Compact only clusters referenced by surviving triangles.
        var remap = [Int32](repeating: -1, count: cCount)
        var compactPos: [Float] = []
        var compactCount = 0
        for i in 0..<survivingTris.count {
            let old = Int(survivingTris[i])
            var mapped = remap[old]
            if mapped == -1 {
                mapped = Int32(compactCount)
                remap[old] = mapped
                let p = solvedPos[old]
                compactPos.append(Float(p.x))
                compactPos.append(Float(p.y))
                compactPos.append(Float(p.z))
                compactCount += 1
            }
            survivingTris[i] = UInt32(mapped)
        }

        guard compactCount > 0, !survivingTris.isEmpty else {
            throw GaussianRenderer.Failure("Mesh simplification collapsed all triangles.")
        }

        // Accumulate and average only attributes present on source.
        let outColors = averageVec4Attribute(
            source.colors, vCount: vCount, clusterCount: compactCount, remap: remap,
            vertexToCluster: vertexToCluster, clampUnitRange: source.isPBR
        )
        let outNormals = averageNormalAttribute(source.normals, vCount: vCount, clusterCount: compactCount, remap: remap, vertexToCluster: vertexToCluster)
        let outUVs: TriangleData.UVs?
        switch source.uvs {
        case .vertex(let uvData):
            let avg = averageVec2Attribute(uvData, vCount: vCount, clusterCount: compactCount, remap: remap, vertexToCluster: vertexToCluster)
            outUVs = .vertex(avg)
        case .faceVarying:
            outUVs = survivingCornerUV.map { .faceVarying(packFloatData($0)) }
        case nil:
            outUVs = nil
        }
        let outMatIDs = survivingMat.map { packUInt32Data($0) }
        let outOpacity = averageScalarAttribute(source.opacity, vCount: vCount, clusterCount: compactCount, remap: remap, vertexToCluster: vertexToCluster)
        let outMetallic = averageScalarAttribute(source.metallic, vCount: vCount, clusterCount: compactCount, remap: remap, vertexToCluster: vertexToCluster)
        let outRoughness = averageScalarAttribute(source.roughness, vCount: vCount, clusterCount: compactCount, remap: remap, vertexToCluster: vertexToCluster)
        let outOcclusion = averageScalarAttribute(source.occlusion, vCount: vCount, clusterCount: compactCount, remap: remap, vertexToCluster: vertexToCluster)
        let outEmissive = averageVec3Attribute(source.emissive, vCount: vCount, clusterCount: compactCount, remap: remap, vertexToCluster: vertexToCluster, clampNonNegative: true)

        let outData = try TriangleData(
            positions: packFloatData(compactPos),
            indices: packUInt32Data(survivingTris),
            colors: outColors,
            normals: outNormals,
            uvs: outUVs,
            materialIDs: outMatIDs,
            opacity: outOpacity,
            metallic: outMetallic,
            roughness: outRoughness,
            occlusion: outOcclusion,
            emissive: outEmissive,
            materials: source.materials,
            textures: source.textures
        )

        let err = measureGeometricError(
            source: source,
            boundaryFlags: vertexFlags
        ) { vertex in
            solvedPos[Int(vertexToCluster[vertex])]
        }
        return (outData, err.isFinite ? err : Float(cellSize))
    }

    /// Measures unweighted surface deviation (p99 point-to-plane error plus
    /// perpendicular boundary-line recession) over up to 65,536 evenly sampled
    /// original triangles. Independent of solver crease/boundary quadric weights.
    private static func measureGeometricError(
        source: TriangleData,
        boundaryFlags: [UInt8],
        mappedPosition: (Int) -> SIMD3<Double>
    ) -> Float {
        let fCount = source.triangleCount
        let fStride = max(1, fCount / 65_536)
        var errors: [Double] = []
        errors.reserveCapacity(min(fCount, 65_536) * 4)
        source.positions.withUnsafeBytes { pBytes in
            source.indices.withUnsafeBytes { iBytes in
                var f = 0
                while f < fCount {
                    let (i0, i1, i2) = loadTri(iBytes, tri: f)
                    let v0 = Int(i0), v1 = Int(i1), v2 = Int(i2)
                    let p0 = loadVec3D(pBytes, vertex: v0)
                    let p1 = loadVec3D(pBytes, vertex: v1)
                    let p2 = loadVec3D(pBytes, vertex: v2)
                    let cr = simd_cross(p1 - p0, p2 - p0)
                    let len = simd_length(cr)
                    if len > 1e-18 {
                        let fn = cr / len
                        let q0 = mappedPosition(v0)
                        let q1 = mappedPosition(v1)
                        let q2 = mappedPosition(v2)
                        errors.append(abs(simd_dot(q0 - p0, fn)))
                        errors.append(abs(simd_dot(q1 - p0, fn)))
                        errors.append(abs(simd_dot(q2 - p0, fn)))
                        let edges: [(Int, Int, SIMD3<Double>, SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)] = [
                            (v0, v1, p0, p1, q0, q1),
                            (v1, v2, p1, p2, q1, q2),
                            (v2, v0, p2, p0, q2, q0),
                        ]
                        for (a, b, pa, pb, qa, qb) in edges {
                            if (boundaryFlags[a] & flagBoundary) != 0 && (boundaryFlags[b] & flagBoundary) != 0 {
                                let edge = pb - pa
                                let edgeLen = simd_length(edge)
                                if edgeLen > 1e-12 {
                                    let dir = edge / edgeLen
                                    errors.append(simd_length(simd_cross(qa - pa, dir)))
                                    errors.append(simd_length(simd_cross(qb - pa, dir)))
                                }
                            }
                        }
                    }
                    f += fStride
                }
            }
        }
        guard !errors.isEmpty else { return 0 }
        errors.sort()
        let idx = min(errors.count - 1, Int(Double(errors.count) * 0.99))
        let val = Float(errors[idx])
        return (val.isFinite && val >= 0) ? val : 0
    }

    private static func averageScalarAttribute(
        _ data: Data?, vCount: Int, clusterCount: Int, remap: [Int32], vertexToCluster: [Int32]
    ) -> Data? {
        guard let data else { return nil }
        var sum = [Double](repeating: 0, count: clusterCount)
        var cnt = [Int32](repeating: 0, count: clusterCount)
        data.withUnsafeBytes { bytes in
            for v in 0..<vCount {
                let mapped = Int(remap[Int(vertexToCluster[v])])
                guard mapped >= 0 else { continue }
                sum[mapped] += Double(bytes.loadUnaligned(fromByteOffset: v * 4, as: Float.self))
                cnt[mapped] &+= 1
            }
        }
        var out = [Float](repeating: 0, count: clusterCount)
        for c in 0..<clusterCount {
            let val = Float(sum[c] / Double(max(1, Int(cnt[c]))))
            out[c] = min(max(val, 0), 1)
        }
        return packFloatData(out)
    }

    private static func averageVec2Attribute(
        _ data: Data, vCount: Int, clusterCount: Int, remap: [Int32], vertexToCluster: [Int32]
    ) -> Data {
        var sum = [SIMD2<Double>](repeating: .zero, count: clusterCount)
        var cnt = [Int32](repeating: 0, count: clusterCount)
        data.withUnsafeBytes { bytes in
            for v in 0..<vCount {
                let mapped = Int(remap[Int(vertexToCluster[v])])
                guard mapped >= 0 else { continue }
                let uv = loadVec2(bytes, index: v)
                sum[mapped] += SIMD2(Double(uv.x), Double(uv.y))
                cnt[mapped] &+= 1
            }
        }
        var out = [Float](repeating: 0, count: clusterCount * 2)
        for c in 0..<clusterCount {
            let inv = 1.0 / Double(max(1, Int(cnt[c])))
            out[c * 2] = Float(sum[c].x * inv)
            out[c * 2 + 1] = Float(sum[c].y * inv)
        }
        return packFloatData(out)
    }

    private static func averageVec3Attribute(
        _ data: Data?, vCount: Int, clusterCount: Int, remap: [Int32], vertexToCluster: [Int32],
        clampNonNegative: Bool
    ) -> Data? {
        guard let data else { return nil }
        var sum = [SIMD3<Double>](repeating: .zero, count: clusterCount)
        var cnt = [Int32](repeating: 0, count: clusterCount)
        data.withUnsafeBytes { bytes in
            for v in 0..<vCount {
                let mapped = Int(remap[Int(vertexToCluster[v])])
                guard mapped >= 0 else { continue }
                sum[mapped] += loadVec3D(bytes, vertex: v)
                cnt[mapped] &+= 1
            }
        }
        var out = [Float](repeating: 0, count: clusterCount * 3)
        for c in 0..<clusterCount {
            let inv = 1.0 / Double(max(1, Int(cnt[c])))
            var v = sum[c] * inv
            if clampNonNegative {
                v = simd_max(v, .zero)
            }
            out[c * 3] = Float(v.x)
            out[c * 3 + 1] = Float(v.y)
            out[c * 3 + 2] = Float(v.z)
        }
        return packFloatData(out)
    }

    private static func averageVec4Attribute(
        _ data: Data?, vCount: Int, clusterCount: Int, remap: [Int32], vertexToCluster: [Int32],
        clampUnitRange: Bool
    ) -> Data? {
        guard let data else { return nil }
        var sum = [SIMD4<Double>](repeating: .zero, count: clusterCount)
        var cnt = [Int32](repeating: 0, count: clusterCount)
        data.withUnsafeBytes { bytes in
            for v in 0..<vCount {
                let mapped = Int(remap[Int(vertexToCluster[v])])
                guard mapped >= 0 else { continue }
                let col = loadVec4(bytes, vertex: v)
                sum[mapped] += SIMD4(Double(col.x), Double(col.y), Double(col.z), Double(col.w))
                cnt[mapped] &+= 1
            }
        }
        var out = [Float](repeating: 0, count: clusterCount * 4)
        for c in 0..<clusterCount {
            let inv = 1.0 / Double(max(1, Int(cnt[c])))
            var r = Float(sum[c].x * inv)
            var g = Float(sum[c].y * inv)
            var b = Float(sum[c].z * inv)
            var a = Float(sum[c].w * inv)
            if clampUnitRange {
                r = min(max(r, 0), 1)
                g = min(max(g, 0), 1)
                b = min(max(b, 0), 1)
                a = min(max(a, 0), 1)
            }
            out[c * 4] = r
            out[c * 4 + 1] = g
            out[c * 4 + 2] = b
            out[c * 4 + 3] = a
        }
        return packFloatData(out)
    }

    private static func averageNormalAttribute(
        _ data: Data?, vCount: Int, clusterCount: Int, remap: [Int32], vertexToCluster: [Int32]
    ) -> Data? {
        guard let data else { return nil }
        var sum = [SIMD3<Double>](repeating: .zero, count: clusterCount)
        var fallback = [SIMD3<Float>](repeating: SIMD3(0, 0, 1), count: clusterCount)
        data.withUnsafeBytes { bytes in
            for v in 0..<vCount {
                let mapped = Int(remap[Int(vertexToCluster[v])])
                guard mapped >= 0 else { continue }
                let n = loadVec3(bytes, vertex: v)
                if sum[mapped] == .zero { fallback[mapped] = n }
                sum[mapped] += SIMD3(Double(n.x), Double(n.y), Double(n.z))
            }
        }
        var out = [Float](repeating: 0, count: clusterCount * 3)
        for c in 0..<clusterCount {
            let len = simd_length(sum[c])
            let n: SIMD3<Float> = len > 1e-8
                ? SIMD3(Float(sum[c].x / len), Float(sum[c].y / len), Float(sum[c].z / len))
                : fallback[c]
            let nLen = simd_length(n)
            let unit = nLen > 1e-6 ? (n / nLen) : SIMD3(0, 0, 1)
            out[c * 3] = min(max(unit.x, -1), 1)
            out[c * 3 + 1] = min(max(unit.y, -1), 1)
            out[c * 3 + 2] = min(max(unit.z, -1), 1)
        }
        return packFloatData(out)
    }

    // MARK: - Stage B: Exact Link-Checked, Fold-Safe Edge-Collapse QEM

    private static func edgeCollapseSimplify(
        _ source: TriangleData,
        targetTriangles: Int,
        options: Options
    ) throws -> (data: TriangleData, error: Float) {
        let vCount = source.vertexCount
        let fCount = source.triangleCount
        let cosHard = cos(Double(options.hardEdgeAngleDegrees) * .pi / 180.0)

        var pos = [SIMD3<Double>](repeating: .zero, count: vCount)
        source.positions.withUnsafeBytes { bytes in
            for v in 0..<vCount {
                pos[v] = loadVec3D(bytes, vertex: v)
            }
        }

        var tris = [UInt32](repeating: 0, count: fCount * 3)
        source.indices.withUnsafeBytes { bytes in
            for f in 0..<fCount {
                let (a, b, c) = loadTri(bytes, tri: f)
                tris[f * 3] = a
                tris[f * 3 + 1] = b
                tris[f * 3 + 2] = c
            }
        }

        var aliveTri = [Bool](repeating: true, count: fCount)
        var aliveVert = [Bool](repeating: true, count: vCount)
        var aliveTriCount = fCount

        // Load optional attributes (preserving nil exactly).
        var colors: [SIMD4<Float>]? = nil
        if let d = source.colors {
            colors = [SIMD4<Float>](repeating: .zero, count: vCount)
            d.withUnsafeBytes { bytes in
                for v in 0..<vCount { colors![v] = loadVec4(bytes, vertex: v) }
            }
        }
        var normals: [SIMD3<Float>]? = nil
        if let d = source.normals {
            normals = [SIMD3<Float>](repeating: .zero, count: vCount)
            d.withUnsafeBytes { bytes in
                for v in 0..<vCount { normals![v] = loadVec3(bytes, vertex: v) }
            }
        }
        var vertexUVs: [SIMD2<Float>]? = nil
        var cornerUVs: [SIMD2<Float>]? = nil
        switch source.uvs {
        case .vertex(let d):
            vertexUVs = [SIMD2<Float>](repeating: .zero, count: vCount)
            d.withUnsafeBytes { bytes in
                for v in 0..<vCount { vertexUVs![v] = loadVec2(bytes, index: v) }
            }
        case .faceVarying(let d):
            cornerUVs = [SIMD2<Float>](repeating: .zero, count: fCount * 3)
            d.withUnsafeBytes { bytes in
                for i in 0..<(fCount * 3) { cornerUVs![i] = loadVec2(bytes, index: i) }
            }
        case nil:
            break
        }
        var matIDs: [UInt32]? = nil
        if let d = source.materialIDs {
            matIDs = [UInt32](repeating: 0, count: fCount)
            d.withUnsafeBytes { bytes in
                for f in 0..<fCount { matIDs![f] = bytes.loadUnaligned(fromByteOffset: f * 4, as: UInt32.self) }
            }
        }
        var opacity = loadScalarArray(source.opacity, count: vCount)
        var metallic = loadScalarArray(source.metallic, count: vCount)
        var roughness = loadScalarArray(source.roughness, count: vCount)
        var occlusion = loadScalarArray(source.occlusion, count: vCount)
        var emissive: [SIMD3<Float>]? = nil
        if let d = source.emissive {
            emissive = [SIMD3<Float>](repeating: .zero, count: vCount)
            d.withUnsafeBytes { bytes in
                for v in 0..<vCount { emissive![v] = loadVec3(bytes, vertex: v) }
            }
        }

        // Build initial CSR vertex -> triangle adjacency.
        var offsets = [Int](repeating: 0, count: vCount + 1)
        var adjTris: [Int] = []
        func rebuildCSR() {
            offsets.withUnsafeMutableBufferPointer { buf in buf.initialize(repeating: 0) }
            for f in 0..<fCount where aliveTri[f] {
                offsets[Int(tris[f * 3]) + 1] += 1
                offsets[Int(tris[f * 3 + 1]) + 1] += 1
                offsets[Int(tris[f * 3 + 2]) + 1] += 1
            }
            for v in 0..<vCount { offsets[v + 1] += offsets[v] }
            if adjTris.count < offsets[vCount] {
                adjTris = [Int](repeating: 0, count: offsets[vCount])
            }
            var cursor = offsets
            for f in 0..<fCount where aliveTri[f] {
                let a = Int(tris[f * 3])
                let b = Int(tris[f * 3 + 1])
                let c = Int(tris[f * 3 + 2])
                adjTris[cursor[a]] = f; cursor[a] += 1
                adjTris[cursor[b]] = f; cursor[b] += 1
                adjTris[cursor[c]] = f; cursor[c] += 1
            }
        }

        @inline(__always)
        func faceNormal(_ f: Int) -> (normal: SIMD3<Double>, area: Double) {
            let p0 = pos[Int(tris[f * 3])]
            let p1 = pos[Int(tris[f * 3 + 1])]
            let p2 = pos[Int(tris[f * 3 + 2])]
            let cr = simd_cross(p1 - p0, p2 - p0)
            let len = simd_length(cr)
            guard len > 1e-18 else { return (.zero, 0) }
            return (cr / len, 0.5 * len)
        }

        rebuildCSR()

        // Initialize per-vertex quadrics and classify boundary, material-seam,
        // UV-seam, hard-edge, and corner vertices via exact edge inspection.
        var quadrics = [Quadric](repeating: Quadric(), count: vCount)
        var vertexWeight = [Double](repeating: 0, count: vCount)
        var vertexFlags = [UInt8](repeating: 0, count: vCount)
        var vertMat = [UInt32](repeating: materialUnseen, count: vCount)
        var seamEdgeCount = [Int32](repeating: 0, count: vCount)

        for f in 0..<fCount {
            if f & (cancelInterval - 1) == 0 { try Task.checkCancellation() }
            let (fn, area) = faceNormal(f)
            let a = Int(tris[f * 3]), b = Int(tris[f * 3 + 1]), c = Int(tris[f * 3 + 2])
            if a == b || b == c || c == a {
                aliveTri[f] = false
                aliveTriCount -= 1
                continue
            }
            if area > 0 {
                quadrics[a].addPlane(normal: fn, point: pos[a], weight: area)
                quadrics[b].addPlane(normal: fn, point: pos[b], weight: area)
                quadrics[c].addPlane(normal: fn, point: pos[c], weight: area)
                vertexWeight[a] += area
                vertexWeight[b] += area
                vertexWeight[c] += area
            }
            if let matIDs {
                let m = matIDs[f]
                for v in [a, b, c] {
                    if vertMat[v] == materialUnseen { vertMat[v] = m }
                    else if vertMat[v] != m {
                        vertMat[v] = materialSeam
                        vertexFlags[v] |= flagMatSeam
                    }
                }
            }
        }

        // Edge-level boundary, crease, material-boundary, and UV-seam planes.
        let bWeight = Double(options.boundaryWeight)
        let cWeight = Double(options.creaseWeight)
        for u in 0..<vCount {
            if u & (cancelInterval - 1) == 0 { try Task.checkCancellation() }
            let start = offsets[u], end = offsets[u + 1]
            if start == end { aliveVert[u] = false; continue }
            var neighbors: [(v: Int, triCount: Int, t0: Int, t1: Int)] = []
            neighbors.reserveCapacity(12)
            for idx in start..<end {
                let f = adjTris[idx]
                let a = Int(tris[f * 3]), b = Int(tris[f * 3 + 1]), c = Int(tris[f * 3 + 2])
                for w in [a, b, c] where w != u {
                    if let posIdx = neighbors.firstIndex(where: { $0.v == w }) {
                        neighbors[posIdx].triCount += 1
                        neighbors[posIdx].t1 = f
                    } else {
                        neighbors.append((w, 1, f, -1))
                    }
                }
            }
            for nb in neighbors where u < nb.v {
                let edge = pos[nb.v] - pos[u]
                let edgeLen = simd_length(edge)
                guard edgeLen > 1e-12 else { continue }
                let n0 = faceNormal(nb.t0).normal
                let isBoundary = nb.triCount == 1
                var isCrease = false
                if !isBoundary && nb.t1 >= 0 {
                    let n1 = faceNormal(nb.t1).normal
                    if simd_dot(n0, n1) < cosHard {
                        vertexFlags[u] |= flagHardEdge
                        vertexFlags[nb.v] |= flagHardEdge
                        isCrease = true
                    }
                    if options.preserveMaterialBoundaries, let matIDs, matIDs[nb.t0] != matIDs[nb.t1] {
                        vertexFlags[u] |= flagMatSeam
                        vertexFlags[nb.v] |= flagMatSeam
                        isCrease = true
                    }
                    if options.preserveUVSeams, let cornerUVs {
                        let uv0 = cornerUVFor(tri: nb.t0, vertex: u, tris: tris, cornerUVs: cornerUVs)
                        let uv1 = cornerUVFor(tri: nb.t1, vertex: u, tris: tris, cornerUVs: cornerUVs)
                        let vv0 = cornerUVFor(tri: nb.t0, vertex: nb.v, tris: tris, cornerUVs: cornerUVs)
                        let vv1 = cornerUVFor(tri: nb.t1, vertex: nb.v, tris: tris, cornerUVs: cornerUVs)
                        if simd_length(uv0 - uv1) > 1e-4 || simd_length(vv0 - vv1) > 1e-4 {
                            vertexFlags[u] |= flagUVSeam
                            vertexFlags[nb.v] |= flagUVSeam
                            isCrease = true
                        }
                    }
                }
                if (options.preserveBoundaries && isBoundary) || isCrease {
                    if isBoundary {
                        vertexFlags[u] |= flagBoundary
                        vertexFlags[nb.v] |= flagBoundary
                    }
                    seamEdgeCount[u] += 1
                    seamEdgeCount[nb.v] += 1
                    let perp = simd_cross(edge / edgeLen, n0)
                    let plen = simd_length(perp)
                    if plen > 1e-12 {
                        let pn = perp / plen
                        let pw = edgeLen * edgeLen * (isBoundary ? bWeight : cWeight)
                        quadrics[u].addPlane(normal: pn, point: pos[u], weight: pw)
                        quadrics[nb.v].addPlane(normal: pn, point: pos[nb.v], weight: pw)
                    }
                }
            }
        }
        for v in 0..<vCount where seamEdgeCount[v] >= 3 {
            vertexFlags[v] |= flagCorner
        }

        // Track original boundary flags and union-find collapse provenance for
        // unweighted geometric error measurement after decimation.
        let origBoundaryFlags = vertexFlags
        var collapseParent = [Int32](repeating: -1, count: vCount)
        var passLock = [Int32](repeating: 0, count: vCount)
        var passToken: Int32 = 0
        var candidateU: [Int] = []
        var candidateV: [Int] = []
        var candidatePos: [SIMD3<Double>] = []
        var candidateCost: [Double] = []
        var candidateOrder: [Int] = []

        // Iterative pass-based greedy independent-set edge collapses.
        let attrWeight = Double(options.attributeWeight)
        while aliveTriCount > targetTriangles {
            try Task.checkCancellation()
            rebuildCSR()
            passToken &+= 1
            candidateU.removeAll(keepingCapacity: true)
            candidateV.removeAll(keepingCapacity: true)
            candidatePos.removeAll(keepingCapacity: true)
            candidateCost.removeAll(keepingCapacity: true)

            for u in 0..<vCount where aliveVert[u] {
                if u & (cancelInterval - 1) == 0 { try Task.checkCancellation() }
                let start = offsets[u], end = offsets[u + 1]
                if start == end { aliveVert[u] = false; continue }
                let fu = vertexFlags[u]
                if (fu & flagCorner) != 0 { continue }

                var bestV = -1
                var bestCost = Double.infinity
                var bestPos = SIMD3<Double>.zero

                // Collect unique 1-ring neighbors for u.
                var nbs: [Int] = []
                nbs.reserveCapacity(12)
                for idx in start..<end {
                    let f = adjTris[idx]
                    guard aliveTri[f] else { continue }
                    let a = Int(tris[f * 3]), b = Int(tris[f * 3 + 1]), c = Int(tris[f * 3 + 2])
                    for w in [a, b, c] where w != u && aliveVert[w] && !nbs.contains(w) {
                        nbs.append(w)
                    }
                }

                for v in nbs {
                    let fv = vertexFlags[v]
                    // Respect boundary/material/UV-seam collapse rules.
                    if options.preserveBoundaries && (fu & flagBoundary) != 0 && (fv & flagBoundary) == 0 {
                        continue
                    }
                    if options.preserveMaterialBoundaries && matIDs != nil {
                        let mu = vertMat[u], mv = vertMat[v]
                        if mu != materialSeam && mv != materialSeam && mu != mv { continue }
                        if (fu & flagMatSeam) != 0 && (fv & flagMatSeam) == 0 { continue }
                    }
                    if options.preserveUVSeams, let vertexUVs {
                        let d = vertexUVs[u] - vertexUVs[v]
                        if simd_dot(d, d) > 0.04 { continue }
                    }

                    let q = quadrics[u] + quadrics[v]
                    let pu = pos[u], pv = pos[v]
                    let mid = 0.5 * (pu + pv)
                    let minBox = simd_min(pu, pv)
                    let maxBox = simd_max(pu, pv)
                    let keepV = (fv & flagBoundary) != 0 || (fv & flagCorner) != 0 || (fv & flagMatSeam) != 0
                    let targetP: SIMD3<Double>
                    let qErr: Double
                    if keepV {
                        targetP = pv
                        qErr = q.evaluate(pv)
                    } else {
                        let opt = q.optimalPosition(fallback: mid, clampMin: minBox, clampMax: maxBox)
                        let eOpt = q.evaluate(opt)
                        let eMid = q.evaluate(mid)
                        let eU = q.evaluate(pu)
                        let eV = q.evaluate(pv)
                        if eOpt <= eMid && eOpt <= eU && eOpt <= eV {
                            targetP = opt; qErr = eOpt
                        } else if eMid <= eU && eMid <= eV {
                            targetP = mid; qErr = eMid
                        } else if eV <= eU {
                            targetP = pv; qErr = eV
                        } else {
                            targetP = pu; qErr = eU
                        }
                    }

                    var penalty = 0.0
                    if attrWeight > 0 {
                        if let colors {
                            let dc = colors[u] - colors[v]
                            penalty += Double(simd_dot(dc, dc)) * attrWeight
                        }
                        if let vertexUVs {
                            let du = vertexUVs[u] - vertexUVs[v]
                            penalty += Double(simd_dot(du, du)) * attrWeight * 4.0
                        }
                    }
                    let cost = qErr + penalty
                    if cost < bestCost {
                        bestCost = cost
                        bestV = v
                        bestPos = targetP
                    }
                }

                if bestV != -1 {
                    candidateU.append(u)
                    candidateV.append(bestV)
                    candidatePos.append(bestPos)
                    candidateCost.append(bestCost)
                }
            }

            if candidateU.isEmpty { break }
            candidateOrder.removeAll(keepingCapacity: true)
            candidateOrder.reserveCapacity(candidateU.count)
            for i in 0..<candidateU.count { candidateOrder.append(i) }
            candidateOrder.sort { candidateCost[$0] < candidateCost[$1] }

            var accepted = 0
            for ci in candidateOrder {
                if aliveTriCount <= targetTriangles { break }
                let u = candidateU[ci]
                let v = candidateV[ci]
                guard aliveVert[u], aliveVert[v], u != v else { continue }
                guard passLock[u] != passToken, passLock[v] != passToken else { continue }

                // Gather incident triangles of u and v; verify link condition & fold-over.
                let uStart = offsets[u], uEnd = offsets[u + 1]
                let vStart = offsets[v], vEnd = offsets[v + 1]
                var uNeighbors: [Int] = []
                var sharedTris = 0
                for idx in uStart..<uEnd {
                    let f = adjTris[idx]
                    guard aliveTri[f] else { continue }
                    let a = Int(tris[f * 3]), b = Int(tris[f * 3 + 1]), c = Int(tris[f * 3 + 2])
                    if a == v || b == v || c == v {
                        sharedTris += 1
                    }
                    for w in [a, b, c] where w != u && w != v && !uNeighbors.contains(w) {
                        uNeighbors.append(w)
                    }
                }
                guard sharedTris > 0 else { continue }

                var vNeighbors: [Int] = []
                var sharedVerts = 0
                for idx in vStart..<vEnd {
                    let f = adjTris[idx]
                    guard aliveTri[f] else { continue }
                    let a = Int(tris[f * 3]), b = Int(tris[f * 3 + 1]), c = Int(tris[f * 3 + 2])
                    for w in [a, b, c] where w != u && w != v && !vNeighbors.contains(w) {
                        vNeighbors.append(w)
                        if uNeighbors.contains(w) { sharedVerts += 1 }
                    }
                }
                // Discrete manifold link condition prevents non-manifold pinches and holes.
                guard sharedVerts == sharedTris else { continue }
                // Avoid pinching two separate boundary chains together via an interior edge.
                if options.preserveBoundaries && (vertexFlags[u] & flagBoundary) != 0
                    && (vertexFlags[v] & flagBoundary) != 0 && sharedTris >= 2 {
                    continue
                }

                let pNew = candidatePos[ci]
                let pu = pos[u], pv = pos[v]
                let moveV = simd_length_squared(pNew - pv) > 1e-24

                // Winding/fold-over check on every surviving triangle incident to u or v.
                var valid = true
                for idx in uStart..<uEnd where valid {
                    let f = adjTris[idx]
                    guard aliveTri[f] else { continue }
                    let a = Int(tris[f * 3]), b = Int(tris[f * 3 + 1]), c = Int(tris[f * 3 + 2])
                    if a == v || b == v || c == v { continue }
                    let nOld = simd_cross(pos[b] - pos[a], pos[c] - pos[a])
                    let na = (a == u ? pNew : pos[a])
                    let nb = (b == u ? pNew : pos[b])
                    let nc = (c == u ? pNew : pos[c])
                    let nNew = simd_cross(nb - na, nc - na)
                    let lo = simd_length_squared(nOld), ln = simd_length_squared(nNew)
                    if ln <= 1e-20 || (lo > 1e-20 && simd_dot(nOld, nNew) < 0.2 * sqrt(lo * ln)) {
                        valid = false
                    }
                }
                if valid && moveV {
                    for idx in vStart..<vEnd where valid {
                        let f = adjTris[idx]
                        guard aliveTri[f] else { continue }
                        let a = Int(tris[f * 3]), b = Int(tris[f * 3 + 1]), c = Int(tris[f * 3 + 2])
                        if a == u || b == u || c == u { continue }
                        let nOld = simd_cross(pos[b] - pos[a], pos[c] - pos[a])
                        let na = (a == v ? pNew : pos[a])
                        let nb = (b == v ? pNew : pos[b])
                        let nc = (c == v ? pNew : pos[c])
                        let nNew = simd_cross(nb - na, nc - na)
                        let lo = simd_length_squared(nOld), ln = simd_length_squared(nNew)
                        if ln <= 1e-20 || (lo > 1e-20 && simd_dot(nOld, nNew) < 0.2 * sqrt(lo * ln)) {
                            valid = false
                        }
                    }
                }
                guard valid else { continue }

                // Lock u, v, and both 1-rings so this pass's collapses remain independent.
                passLock[u] = passToken
                passLock[v] = passToken
                for w in uNeighbors { passLock[w] = passToken }
                for w in vNeighbors { passLock[w] = passToken }

                // Interpolate present attributes along (u -> v).
                let edgeVec = pv - pu
                let edgeLenSq = simd_length_squared(edgeVec)
                let t: Float = edgeLenSq > 1e-20
                    ? Float(min(max(simd_dot(pNew - pu, edgeVec) / edgeLenSq, 0), 1)) : 1
                let oneMinusT = 1 - t
                if colors != nil {
                    let blended = colors![u] * oneMinusT + colors![v] * t
                    colors![v] = source.isPBR ? simd_clamp(blended, .zero, SIMD4<Float>(repeating: 1)) : blended
                }
                if normals != nil {
                    let blended = normals![u] * oneMinusT + normals![v] * t
                    let len = simd_length(blended)
                    normals![v] = len > 1e-6 ? (blended / len) : normals![v]
                }
                if vertexUVs != nil { vertexUVs![v] = vertexUVs![u] * oneMinusT + vertexUVs![v] * t }
                if opacity != nil { opacity![v] = min(max(opacity![u] * oneMinusT + opacity![v] * t, 0), 1) }
                if metallic != nil { metallic![v] = min(max(metallic![u] * oneMinusT + metallic![v] * t, 0), 1) }
                if roughness != nil { roughness![v] = min(max(roughness![u] * oneMinusT + roughness![v] * t, 0), 1) }
                if occlusion != nil { occlusion![v] = min(max(occlusion![u] * oneMinusT + occlusion![v] * t, 0), 1) }
                if emissive != nil { emissive![v] = simd_max(emissive![u] * oneMinusT + emissive![v] * t, .zero) }

                // Apply collapse.
                pos[v] = pNew
                quadrics[v].formUnion(quadrics[u])
                vertexWeight[v] += vertexWeight[u]
                vertexFlags[v] |= vertexFlags[u]
                collapseParent[u] = Int32(v)
                aliveVert[u] = false

                for idx in uStart..<uEnd {
                    let f = adjTris[idx]
                    guard aliveTri[f] else { continue }
                    let base = f * 3
                    let a = Int(tris[base]), b = Int(tris[base + 1]), c = Int(tris[base + 2])
                    if a == v || b == v || c == v {
                        aliveTri[f] = false
                        aliveTriCount -= 1
                    } else {
                        if a == u { tris[base] = UInt32(v) }
                        if b == u { tris[base + 1] = UInt32(v) }
                        if c == u { tris[base + 2] = UInt32(v) }
                    }
                }
                accepted += 1
            }

            if accepted == 0 { break }
        }

        // Compact surviving vertices and triangles.
        var remap = [Int32](repeating: -1, count: vCount)
        var outPos: [Float] = []
        var outTris: [UInt32] = []
        var outMat: [UInt32]? = matIDs != nil ? [] : nil
        var outCornerUV: [Float]? = cornerUVs != nil ? [] : nil
        outPos.reserveCapacity(vCount * 3)
        outTris.reserveCapacity(aliveTriCount * 3)

        var newV = 0
        for f in 0..<fCount where aliveTri[f] {
            let base = f * 3
            let old = [Int(tris[base]), Int(tris[base + 1]), Int(tris[base + 2])]
            if old[0] == old[1] || old[1] == old[2] || old[0] == old[2] { continue }
            for corner in 0..<3 {
                let ov = old[corner]
                var mapped = remap[ov]
                if mapped == -1 {
                    mapped = Int32(newV)
                    remap[ov] = mapped
                    let p = pos[ov]
                    outPos.append(Float(p.x))
                    outPos.append(Float(p.y))
                    outPos.append(Float(p.z))
                    newV += 1
                }
                outTris.append(UInt32(mapped))
                if let cornerUVs {
                    let uv = cornerUVs[base + corner]
                    outCornerUV!.append(uv.x)
                    outCornerUV!.append(uv.y)
                }
            }
            if let matIDs { outMat!.append(matIDs[f]) }
        }

        guard newV > 0, !outTris.isEmpty else {
            throw GaussianRenderer.Failure("Mesh simplification collapsed all triangles.")
        }

        let outColors = compactVec4(colors, vCount: vCount, newV: newV, remap: remap)
        let outNormals = compactNormals(normals, vCount: vCount, newV: newV, remap: remap)
        let outUVs: TriangleData.UVs?
        if let vertexUVs {
            var packed = [Float](repeating: 0, count: newV * 2)
            for v in 0..<vCount {
                let m = Int(remap[v]); guard m >= 0 else { continue }
                packed[m * 2] = vertexUVs[v].x
                packed[m * 2 + 1] = vertexUVs[v].y
            }
            outUVs = .vertex(packFloatData(packed))
        } else if let outCornerUV {
            outUVs = .faceVarying(packFloatData(outCornerUV))
        } else {
            outUVs = nil
        }
        let outEmissive = compactVec3(emissive, vCount: vCount, newV: newV, remap: remap)
        let outOpacity = compactScalar(opacity, vCount: vCount, newV: newV, remap: remap)
        let outMetallic = compactScalar(metallic, vCount: vCount, newV: newV, remap: remap)
        let outRoughness = compactScalar(roughness, vCount: vCount, newV: newV, remap: remap)
        let outOcclusion = compactScalar(occlusion, vCount: vCount, newV: newV, remap: remap)

        let data = try TriangleData(
            positions: packFloatData(outPos),
            indices: packUInt32Data(outTris),
            colors: outColors,
            normals: outNormals,
            uvs: outUVs,
            materialIDs: outMat.map { packUInt32Data($0) },
            opacity: outOpacity,
            metallic: outMetallic,
            roughness: outRoughness,
            occlusion: outOcclusion,
            emissive: outEmissive,
            materials: source.materials,
            textures: source.textures
        )

        // Path-compress collapse provenance so every original vertex resolves
        // to its surviving representative position.
        for v in 0..<vCount where collapseParent[v] >= 0 {
            var root = v
            while collapseParent[root] >= 0 {
                root = Int(collapseParent[root])
            }
            var cur = v
            while collapseParent[cur] >= 0 {
                let next = Int(collapseParent[cur])
                collapseParent[cur] = Int32(root)
                cur = next
            }
        }
        let error = measureGeometricError(
            source: source,
            boundaryFlags: origBoundaryFlags
        ) { vertex in
            var root = vertex
            if collapseParent[root] >= 0 {
                root = Int(collapseParent[root])
            }
            return pos[root]
        }
        return (data, error)
    }

    @inline(__always)
    private static func cornerUVFor(tri: Int, vertex: Int, tris: [UInt32], cornerUVs: [SIMD2<Float>]) -> SIMD2<Float> {
        let base = tri * 3
        if Int(tris[base]) == vertex { return cornerUVs[base] }
        if Int(tris[base + 1]) == vertex { return cornerUVs[base + 1] }
        return cornerUVs[base + 2]
    }

    private static func loadScalarArray(_ data: Data?, count: Int) -> [Float]? {
        guard let data else { return nil }
        var out = [Float](repeating: 0, count: count)
        data.withUnsafeBytes { bytes in
            for i in 0..<count {
                out[i] = bytes.loadUnaligned(fromByteOffset: i * 4, as: Float.self)
            }
        }
        return out
    }

    private static func compactScalar(_ values: [Float]?, vCount: Int, newV: Int, remap: [Int32]) -> Data? {
        guard let values else { return nil }
        var out = [Float](repeating: 0, count: newV)
        for v in 0..<vCount {
            let m = Int(remap[v]); guard m >= 0 else { continue }
            out[m] = min(max(values[v], 0), 1)
        }
        return packFloatData(out)
    }

    private static func compactVec3(_ values: [SIMD3<Float>]?, vCount: Int, newV: Int, remap: [Int32]) -> Data? {
        guard let values else { return nil }
        var out = [Float](repeating: 0, count: newV * 3)
        for v in 0..<vCount {
            let m = Int(remap[v]); guard m >= 0 else { continue }
            out[m * 3] = max(values[v].x, 0)
            out[m * 3 + 1] = max(values[v].y, 0)
            out[m * 3 + 2] = max(values[v].z, 0)
        }
        return packFloatData(out)
    }

    private static func compactVec4(_ values: [SIMD4<Float>]?, vCount: Int, newV: Int, remap: [Int32]) -> Data? {
        guard let values else { return nil }
        var out = [Float](repeating: 0, count: newV * 4)
        for v in 0..<vCount {
            let m = Int(remap[v]); guard m >= 0 else { continue }
            out[m * 4] = values[v].x
            out[m * 4 + 1] = values[v].y
            out[m * 4 + 2] = values[v].z
            out[m * 4 + 3] = values[v].w
        }
        return packFloatData(out)
    }

    private static func compactNormals(_ values: [SIMD3<Float>]?, vCount: Int, newV: Int, remap: [Int32]) -> Data? {
        guard let values else { return nil }
        var out = [Float](repeating: 0, count: newV * 3)
        for v in 0..<vCount {
            let m = Int(remap[v]); guard m >= 0 else { continue }
            let n = values[v]
            let len = simd_length(n)
            let unit = len > 1e-6 ? (n / len) : SIMD3(0, 0, 1)
            out[m * 3] = min(max(unit.x, -1), 1)
            out[m * 3 + 1] = min(max(unit.y, -1), 1)
            out[m * 3 + 2] = min(max(unit.z, -1), 1)
        }
        return packFloatData(out)
    }
}
