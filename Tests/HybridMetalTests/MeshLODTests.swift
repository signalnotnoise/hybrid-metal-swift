import Foundation
import Metal
import simd
import XCTest
@testable import HybridMetal

final class MeshLODTests: XCTestCase {
    // MARK: - Helpers

    private func packFloats(_ values: [Float]) -> Data {
        values.withUnsafeBytes { Data($0) }
    }

    private func packUInt32(_ values: [UInt32]) -> Data {
        values.withUnsafeBytes { Data($0) }
    }

    /// Subdivided open rectangular grid in the XY plane with slight Z dome curvature.
    private func makeGridMesh(
        nx: Int,
        ny: Int,
        withAttributes: Bool = false,
        faceVaryingUVs: Bool = false,
        twoMaterials: Bool = false,
        bumpZ: Float = 0.25
    ) throws -> TriangleData {
        var pos: [Float] = []
        var col: [Float] = []
        var norm: [Float] = []
        var vuv: [Float] = []
        var opac: [Float] = []
        var met: [Float] = []
        var rough: [Float] = []
        var occ: [Float] = []
        var emis: [Float] = []
        for iy in 0...ny {
            let v = Float(iy) / Float(ny)
            let y = v * 2 - 1
            for ix in 0...nx {
                let u = Float(ix) / Float(nx)
                let x = u * 2 - 1
                let z = bumpZ * (1 - 0.5 * (x * x + y * y))
                pos.append(contentsOf: [x, y, z])
                if withAttributes {
                    col.append(contentsOf: [u, v, 1 - u, 1])
                    let n = simd_normalize(SIMD3<Float>(bumpZ * x, bumpZ * y, 1))
                    norm.append(contentsOf: [min(max(n.x, -1), 1), min(max(n.y, -1), 1), min(max(n.z, -1), 1)])
                    vuv.append(contentsOf: [u, v])
                    opac.append(0.4 + 0.6 * u)
                    met.append(u)
                    rough.append(v)
                    occ.append(0.5 + 0.5 * v)
                    emis.append(contentsOf: [0.1 * u, 0.2 * v, 0])
                }
            }
        }
        var idx: [UInt32] = []
        var mats: [UInt32] = []
        var fuv: [Float] = []
        let stride = nx + 1
        for iy in 0..<ny {
            for ix in 0..<nx {
                let a = UInt32(iy * stride + ix)
                let b = a + 1
                let c = a + UInt32(stride)
                let d = c + 1
                idx.append(contentsOf: [a, b, d, a, d, c])
                let mat: UInt32 = (twoMaterials && ix >= nx / 2) ? 1 : 0
                mats.append(contentsOf: [mat, mat])
                if withAttributes && faceVaryingUVs {
                    let chartOffset: Float = mat == 1 ? 10.0 : 0.0
                    let ua = Float(ix) / Float(nx) + chartOffset
                    let ub = Float(ix + 1) / Float(nx) + chartOffset
                    let va = Float(iy) / Float(ny)
                    let vb = Float(iy + 1) / Float(ny)
                    fuv.append(contentsOf: [ua, va, ub, va, ub, vb, ua, va, ub, vb, ua, vb])
                }
            }
        }
        let uvs: TriangleData.UVs?
        if withAttributes {
            uvs = faceVaryingUVs ? .faceVarying(packFloats(fuv)) : .vertex(packFloats(vuv))
        } else {
            uvs = nil
        }
        return try TriangleData(
            positions: packFloats(pos),
            indices: packUInt32(idx),
            colors: withAttributes ? packFloats(col) : nil,
            normals: withAttributes ? packFloats(norm) : nil,
            uvs: uvs,
            materialIDs: (withAttributes && twoMaterials) ? packUInt32(mats) : nil,
            opacity: withAttributes ? packFloats(opac) : nil,
            metallic: withAttributes ? packFloats(met) : nil,
            roughness: withAttributes ? packFloats(rough) : nil,
            occlusion: withAttributes ? packFloats(occ) : nil,
            emissive: withAttributes ? packFloats(emis) : nil
        )
    }

    /// Closed cube with each face subdivided into `n x n` quads.
    private func makeSubdividedBox(subdivisions n: Int) throws -> TriangleData {
        var pos: [Float] = []
        var idx: [UInt32] = []
        let faces: [(SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)] = [
            ([0, 0, 1], [1, 0, 0], [0, 1, 0]),
            ([0, 0, -1], [0, 1, 0], [1, 0, 0]),
            ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
            ([-1, 0, 0], [0, 0, 1], [0, 1, 0]),
            ([0, 1, 0], [0, 0, 1], [1, 0, 0]),
            ([0, -1, 0], [1, 0, 0], [0, 0, 1]),
        ]
        var vertMap: [SIMD3<Int>: UInt32] = [:]
        func addVert(_ p: SIMD3<Float>) -> UInt32 {
            let key = SIMD3(Int((p.x * 1000).rounded()), Int((p.y * 1000).rounded()), Int((p.z * 1000).rounded()))
            if let existing = vertMap[key] { return existing }
            let id = UInt32(pos.count / 3)
            pos.append(contentsOf: [p.x, p.y, p.z])
            vertMap[key] = id
            return id
        }
        for (normal, right, up) in faces {
            for iy in 0..<n {
                for ix in 0..<n {
                    let u0 = Float(ix) / Float(n) * 2 - 1
                    let u1 = Float(ix + 1) / Float(n) * 2 - 1
                    let v0 = Float(iy) / Float(n) * 2 - 1
                    let v1 = Float(iy + 1) / Float(n) * 2 - 1
                    let a = addVert(normal + right * u0 + up * v0)
                    let b = addVert(normal + right * u1 + up * v0)
                    let c = addVert(normal + right * u0 + up * v1)
                    let d = addVert(normal + right * u1 + up * v1)
                    idx.append(contentsOf: [a, b, d, a, d, c])
                }
            }
        }
        return try TriangleData(positions: packFloats(pos), indices: packUInt32(idx))
    }

    private func meshBounds(_ data: TriangleData) -> (SIMD3<Float>, SIMD3<Float>) {
        var lo = SIMD3<Float>(repeating: .infinity)
        var hi = -lo
        data.positions.withUnsafeBytes { bytes in
            for v in 0..<data.vertexCount {
                let p = SIMD3<Float>(
                    bytes.loadUnaligned(fromByteOffset: v * 12, as: Float.self),
                    bytes.loadUnaligned(fromByteOffset: v * 12 + 4, as: Float.self),
                    bytes.loadUnaligned(fromByteOffset: v * 12 + 8, as: Float.self)
                )
                lo = simd_min(lo, p)
                hi = simd_max(hi, p)
            }
        }
        return (lo, hi)
    }

    @MainActor private func renderPixels(
        _ renderer: GaussianRenderer,
        width: Int = 129,
        height: Int = 129,
        zoom: Float = 1,
        interactive: Bool,
        scene: [GaussianRenderer.Mesh]
    ) async throws -> [UInt8] {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
        desc.usage = [.renderTarget, .shaderRead]
        desc.storageMode = .shared
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: desc))
        let cmd = try renderer.frame(
            texture: target, yaw: 0.4, pitch: 0.3, zoom: zoom,
            interactive: interactive, scene: scene
        )
        await withCheckedContinuation { cont in
            cmd.addCompletedHandler { _ in cont.resume() }
            cmd.commit()
        }
        if let err = cmd.error { throw err }
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        target.getBytes(&bytes, bytesPerRow: width * 4,
                        from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        return bytes
    }

    // MARK: - Tests

    func testTriangleDataAttributeValidation() throws {
        let pos = packFloats([0, 0, 0, 1, 0, 0, 0, 1, 0])
        let idx = packUInt32([0, 1, 2])
        let validNormals = packFloats([0, 0, 1, 0, 0, 1, 0, 0, 1])
        let validColors = packFloats([1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1])
        let validScalar = packFloats([0, 0.5, 1])
        let validEmissive = packFloats([0, 2.5, 0, 0, 0, 0, 1, 1, 1])
        let validMat = packUInt32([0])

        let fullVertexUV = try TriangleData(
            positions: pos, indices: idx, colors: validColors, normals: validNormals,
            uvs: .vertex(packFloats([0, 0, 1, 0, 0, 1])),
            materialIDs: validMat, opacity: validScalar, metallic: validScalar,
            roughness: validScalar, occlusion: validScalar, emissive: validEmissive
        )
        XCTAssertEqual(fullVertexUV.vertexCount, 3)
        XCTAssertEqual(fullVertexUV.triangleCount, 1)
        XCTAssertGreaterThan(fullVertexUV.estimatedByteSize, pos.count + idx.count)

        let fullFaceUV = try TriangleData(
            positions: pos, indices: idx,
            uvs: .faceVarying(packFloats([0, 0, 1, 0, 0, 1])),
            opacity: validScalar
        )
        XCTAssertNil(fullFaceUV.colors)
        XCTAssertNotNil(fullFaceUV.opacity)

        // Reject non-finite positions, bad normal length (strict < 0.01), normal > 1,
        // Int32-overflowing materialID, out-of-range scalar channels, negative emissive.
        XCTAssertThrowsError(try TriangleData(positions: packFloats([.nan, 0, 0, 1, 0, 0, 0, 1, 0]), indices: idx))
        XCTAssertThrowsError(try TriangleData(positions: pos, indices: idx,
                                              normals: packFloats([0, 0, sqrt(1.01), 0, 0, 1, 0, 0, 1])))
        XCTAssertThrowsError(try TriangleData(positions: pos, indices: idx,
                                              normals: packFloats([0, 0, 1.001, 0, 0, 1, 0, 0, 1])))
        XCTAssertThrowsError(try TriangleData(positions: pos, indices: idx,
                                              materialIDs: packUInt32([UInt32(Int32.max) + 1])))
        XCTAssertThrowsError(try TriangleData(positions: pos, indices: idx, opacity: packFloats([0, 1.1, 1])))
        XCTAssertThrowsError(try TriangleData(positions: pos, indices: idx, metallic: packFloats([-0.1, 0.5, 1])))
        XCTAssertThrowsError(try TriangleData(positions: pos, indices: idx, roughness: packFloats([0, .nan, 1])))
        XCTAssertThrowsError(try TriangleData(positions: pos, indices: idx, occlusion: packFloats([0, 2, 1])))
        XCTAssertThrowsError(try TriangleData(positions: pos, indices: idx,
                                              emissive: packFloats([-0.01, 0, 0, 0, 0, 0, 0, 0, 0])))
        XCTAssertThrowsError(try TriangleData(positions: pos, indices: idx,
                                              uvs: .vertex(packFloats([0, 0]))))
        XCTAssertThrowsError(try TriangleData(positions: pos, indices: idx,
                                              uvs: .faceVarying(packFloats([0, 0, 1, 0]))))
    }

    func testSimplifierPreservesValidityWindingBoundariesAndHardEdges() async throws {
        // Open curved grid: check boundary retention and zero degenerate/flipped faces.
        let grid = try makeGridMesh(nx: 12, ny: 12, bumpZ: 0.35)
        let simplifiedGrid = try await MeshSimplifier.simplify(grid, targetTriangleCount: 96)
        XCTAssertLessThan(simplifiedGrid.data.triangleCount, grid.triangleCount)
        XCTAssertLessThanOrEqual(simplifiedGrid.data.triangleCount, 120)
        XCTAssertGreaterThan(simplifiedGrid.geometricError, 0)
        XCTAssertTrue(simplifiedGrid.geometricError.isFinite)

        let (gLo, gHi) = meshBounds(simplifiedGrid.data)
        XCTAssertEqual(gLo.x, -1, accuracy: 0.05)
        XCTAssertEqual(gHi.x, 1, accuracy: 0.05)
        XCTAssertEqual(gLo.y, -1, accuracy: 0.05)
        XCTAssertEqual(gHi.y, 1, accuracy: 0.05)

        // All surviving triangles must be non-degenerate with consistent +Z winding.
        simplifiedGrid.data.positions.withUnsafeBytes { pBytes in
            simplifiedGrid.data.indices.withUnsafeBytes { iBytes in
                for f in 0..<simplifiedGrid.data.triangleCount {
                    let a = Int(iBytes.loadUnaligned(fromByteOffset: f * 12, as: UInt32.self))
                    let b = Int(iBytes.loadUnaligned(fromByteOffset: f * 12 + 4, as: UInt32.self))
                    let c = Int(iBytes.loadUnaligned(fromByteOffset: f * 12 + 8, as: UInt32.self))
                    XCTAssertNotEqual(a, b)
                    XCTAssertNotEqual(b, c)
                    XCTAssertNotEqual(a, c)
                    let p0 = SIMD3<Float>(pBytes.loadUnaligned(fromByteOffset: a * 12, as: Float.self),
                                          pBytes.loadUnaligned(fromByteOffset: a * 12 + 4, as: Float.self),
                                          pBytes.loadUnaligned(fromByteOffset: a * 12 + 8, as: Float.self))
                    let p1 = SIMD3<Float>(pBytes.loadUnaligned(fromByteOffset: b * 12, as: Float.self),
                                          pBytes.loadUnaligned(fromByteOffset: b * 12 + 4, as: Float.self),
                                          pBytes.loadUnaligned(fromByteOffset: b * 12 + 8, as: Float.self))
                    let p2 = SIMD3<Float>(pBytes.loadUnaligned(fromByteOffset: c * 12, as: Float.self),
                                          pBytes.loadUnaligned(fromByteOffset: c * 12 + 4, as: Float.self),
                                          pBytes.loadUnaligned(fromByteOffset: c * 12 + 8, as: Float.self))
                    let n = simd_cross(p1 - p0, p2 - p0)
                    XCTAssertGreaterThan(n.z, 0)
                }
            }
        }

        // Subdivided box: hard edges and exact [-1, 1] silhouette corners must remain intact.
        let box = try makeSubdividedBox(subdivisions: 6)
        let simplifiedBox = try await MeshSimplifier.simplify(box, targetTriangleCount: 96)
        XCTAssertLessThan(simplifiedBox.data.triangleCount, box.triangleCount)
        let (bLo, bHi) = meshBounds(simplifiedBox.data)
        XCTAssertEqual(bLo.x, -1, accuracy: 0.02)
        XCTAssertEqual(bHi.x, 1, accuracy: 0.02)
        XCTAssertEqual(bLo.y, -1, accuracy: 0.02)
        XCTAssertEqual(bHi.y, 1, accuracy: 0.02)
        XCTAssertEqual(bLo.z, -1, accuracy: 0.02)
        XCTAssertEqual(bHi.z, 1, accuracy: 0.02)
    }

    func testSimplifierPreservesColorsNormalsUVSeamsMaterialPartitionsAndPBRChannels() async throws {
        // Geometry-only mesh must NEVER synthesize optional channels.
        let bare = try makeGridMesh(nx: 8, ny: 8, withAttributes: false)
        let bareOut = try await MeshSimplifier.simplify(bare, targetTriangleCount: 40)
        XCTAssertNil(bareOut.data.colors)
        XCTAssertNil(bareOut.data.normals)
        XCTAssertNil(bareOut.data.uvs)
        XCTAssertNil(bareOut.data.materialIDs)
        XCTAssertNil(bareOut.data.opacity)
        XCTAssertNil(bareOut.data.metallic)
        XCTAssertNil(bareOut.data.roughness)
        XCTAssertNil(bareOut.data.occlusion)
        XCTAssertNil(bareOut.data.emissive)

        // Two-material face-varying UV seam mesh with all PBR channels.
        let rich = try makeGridMesh(nx: 10, ny: 10, withAttributes: true, faceVaryingUVs: true, twoMaterials: true)
        let richOut = try await MeshSimplifier.simplify(rich, targetTriangleCount: 80)
        XCTAssertNotNil(richOut.data.colors)
        XCTAssertNotNil(richOut.data.normals)
        XCTAssertNotNil(richOut.data.materialIDs)
        XCTAssertNotNil(richOut.data.opacity)
        XCTAssertNotNil(richOut.data.metallic)
        XCTAssertNotNil(richOut.data.roughness)
        XCTAssertNotNil(richOut.data.occlusion)
        XCTAssertNotNil(richOut.data.emissive)
        // Both material partitions (0 and 1) must survive.
        var matCounts: [UInt32: Int] = [:]
        richOut.data.materialIDs!.withUnsafeBytes { bytes in
            for f in 0..<richOut.data.triangleCount {
                let m = bytes.loadUnaligned(fromByteOffset: f * 4, as: UInt32.self)
                matCounts[m, default: 0] += 1
            }
        }
        XCTAssertGreaterThan(matCounts[0] ?? 0, 0)
        XCTAssertGreaterThan(matCounts[1] ?? 0, 0)

        // Verify no triangle mixes UV charts across the x = 0 seam (chart 0 u in [0,1], chart 1 u in [10,11]).
        guard case .faceVarying(let uvData) = richOut.data.uvs else {
            return XCTFail("Expected faceVarying UVs to be preserved")
        }
        uvData.withUnsafeBytes { bytes in
            for f in 0..<richOut.data.triangleCount {
                let u0 = bytes.loadUnaligned(fromByteOffset: f * 24, as: Float.self)
                let u1 = bytes.loadUnaligned(fromByteOffset: f * 24 + 8, as: Float.self)
                let u2 = bytes.loadUnaligned(fromByteOffset: f * 24 + 16, as: Float.self)
                let inChart0 = (u0 < 2 && u1 < 2 && u2 < 2)
                let inChart1 = (u0 > 8 && u1 > 8 && u2 > 8)
                XCTAssertTrue(inChart0 || inChart1, "UV seam bleed detected: (\(u0), \(u1), \(u2))")
            }
        }

        // Also verify Stage A clustering path preserves vertex UVs & PBR attributes cleanly.
        let vuv = try makeGridMesh(nx: 12, ny: 12, withAttributes: true, faceVaryingUVs: false, twoMaterials: true)
        let clusterOpts = MeshSimplifier.Options(clusteringThreshold: 100)
        let vuvOut = try await MeshSimplifier.simplify(vuv, targetTriangleCount: 80, options: clusterOpts)
        XCTAssertNotNil(vuvOut.data.colors)
        XCTAssertNotNil(vuvOut.data.normals)
        XCTAssertNotNil(vuvOut.data.opacity)
        if case .vertex = vuvOut.data.uvs {} else { XCTFail("Expected vertex UVs preserved") }
    }

    func testTwoStageClusteringAndCascadeMonotonicError() async throws {
        let grid = try makeGridMesh(nx: 24, ny: 24, withAttributes: true, faceVaryingUVs: false, twoMaterials: true)
        // Force Stage A for the first step by lowering clusteringThreshold via direct simplify,
        // then cascade through policy.
        let stageA = try await MeshSimplifier.simplify(
            grid, targetTriangleCount: 400,
            options: MeshSimplifier.Options(clusteringThreshold: 100)
        )
        XCTAssertLessThan(stageA.data.triangleCount, grid.triangleCount)
        XCTAssertGreaterThan(stageA.geometricError, 0)

        let policy = MeshLODPolicy(
            enabled: true,
            minimumTrianglesForLOD: 100,
            targetTriangleCounts: [400, 180, 60]
        )
        let chain = try await MeshSimplifier.buildLODChain(for: stageA.data, policy: policy)
        XCTAssertGreaterThanOrEqual(chain.levels.count, 2)
        var prevCount = stageA.data.triangleCount
        var prevErr: Float = 0
        for level in chain.levels {
            XCTAssertLessThan(level.data.triangleCount, prevCount)
            XCTAssertGreaterThanOrEqual(level.geometricError, prevErr)
            prevCount = level.data.triangleCount
            prevErr = level.geometricError
        }
    }

    @MainActor func testSimplifierCancellationAndStaleResultRejection() async throws {
        let large = try makeGridMesh(nx: 40, ny: 40)
        let task = Task {
            try await MeshSimplifier.buildLODChain(
                for: large,
                policy: MeshLODPolicy(minimumTrianglesForLOD: 10, targetTriangleCounts: [800, 200])
            )
        }
        task.cancel()
        do {
            _ = try await task.value
        } catch is CancellationError {
            // Expected cancellation path.
        }

        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let renderer = try await GaussianRenderer.empty()
        renderer.lodPolicy = MeshLODPolicy(minimumTrianglesForLOD: 10, targetTriangleCounts: [400, 120])
        let box = try makeSubdividedBox(subdivisions: 8)
        let (lo, hi) = meshBounds(box)
        let mesh = GaussianRenderer.Mesh(geometry: box, minimum: lo, maximum: hi)
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 64, height: 64, mipmapped: false)
        desc.usage = .renderTarget
        desc.storageMode = .shared
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: desc))
        _ = try renderer.frame(texture: target, interactive: true, scene: [mesh])
        // Immediately discard cache and switch policy; in-flight build must be rejected cleanly.
        renderer.discardViewportCache()
        renderer.lodPolicy = MeshLODPolicy(minimumTrianglesForLOD: 10, targetTriangleCounts: [200])
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertEqual(renderer.cachedMeshLODBytes, 0)
    }

    @MainActor func testInteractiveLODSelectionHysteresisAndSharedInstancing() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let renderer = try await GaussianRenderer.empty()
        let base = try makeSubdividedBox(subdivisions: 4)
        let l1 = try makeSubdividedBox(subdivisions: 2)
        let l2 = try makeSubdividedBox(subdivisions: 1)
        let chain = MeshSimplifier.Chain(
            originalTriangleCount: base.triangleCount,
            levels: [
                MeshSimplifier.Level(data: l1, targetTriangleCount: l1.triangleCount, geometricError: 0.02, buildDurationSeconds: 0),
                MeshSimplifier.Level(data: l2, targetTriangleCount: l2.triangleCount, geometricError: 0.8, buildDurationSeconds: 0),
            ]
        )
        renderer.lodPolicy = MeshLODPolicy(
            enabled: true,
            minimumTrianglesForLOD: 1,
            maxScreenErrorPixels: 2.0,
            hysteresis: 0.15
        )
        try renderer.setLODChain(chain, for: base)

        let (lo, hi) = meshBounds(base)
        func placed(_ id: UUID, x: Float) -> GaussianRenderer.Mesh {
            var model = matrix_identity_float4x4
            model.columns.3 = SIMD4(x, 0, 0, 1)
            return GaussianRenderer.Mesh(id: id, geometry: base, minimum: lo, maximum: hi, model: model)
        }
        // Yaw = 0 places camera on +X looking toward -X; larger +X is closer.
        let idClose = UUID(), idMid = UUID(), idFar = UUID()
        let scene = [
            placed(idClose, x: 40),
            placed(idMid, x: 20),
            placed(idFar, x: 0),
        ]
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 100, height: 100, mipmapped: false)
        desc.usage = .renderTarget
        desc.storageMode = .shared
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: desc))
        // Radius ~= 21.73, camDist ~= 56.5, focal = 110.
        // Close depth ~= 34.8 (err(L2) ~= 2.53 > 1.7, err(L1) ~= 0.06 <= 1.7 -> level 1).
        // Far depth ~= 74.8 (err(L2) ~= 1.18 <= 1.7 -> level 2).
        _ = try renderer.frame(texture: target, zoom: 1.0, interactive: true, scene: scene)
        // Only one GPU LOD chain is stored despite 3 shared instances.
        let singleChainBytes = l1.positions.count + l1.indices.count + l2.positions.count + l2.indices.count
        XCTAssertEqual(renderer.cachedMeshLODBytes, singleChainBytes)
        let closeLOD = try XCTUnwrap(renderer.lastSelectedMeshLODs[idClose])
        let farLOD = try XCTUnwrap(renderer.lastSelectedMeshLODs[idFar])
        XCTAssertLessThan(closeLOD.level, farLOD.level)

        // Verify hysteresis deadband on a single instance:
        // Use a chain with err(L1) = 0.02, err(L2) = 0.08, radius ~= 1.732, focal = 110.
        // Coarser limit = 2.0 * 0.85 = 1.7 (depth >= 5.18); keep/finer = 2.0 * 1.15 = 2.3 (depth >= 3.83).
        try renderer.setLODChain(
            MeshSimplifier.Chain(
                originalTriangleCount: base.triangleCount,
                levels: [
                    MeshSimplifier.Level(data: l1, targetTriangleCount: l1.triangleCount, geometricError: 0.02, buildDurationSeconds: 0),
                    MeshSimplifier.Level(data: l2, targetTriangleCount: l2.triangleCount, geometricError: 0.08, buildDurationSeconds: 0),
                ]
            ),
            for: base
        )
        let soloID = UUID()
        let solo = GaussianRenderer.Mesh(id: soloID, geometry: base, minimum: lo, maximum: hi)
        // Zoom 1.2 => depth ~= 2.02 (L1 = 1.09 <= 1.7, L2 = 4.35 > 1.7 -> level 1).
        _ = try renderer.frame(texture: target, zoom: 1.2, interactive: true, scene: [solo])
        XCTAssertEqual(renderer.lastSelectedMeshLODs[soloID]?.level, 1)
        // Zoom 0.734 => depth ~= 4.40 (L2 = 2.00 inside deadband -> stays level 1).
        _ = try renderer.frame(texture: target, zoom: 0.734, interactive: true, scene: [solo])
        XCTAssertEqual(renderer.lastSelectedMeshLODs[soloID]?.level, 1)
        // Move past coarser threshold (zoom 0.582 => depth ~= 6.01, L2 = 1.46 <= 1.7 -> level 2).
        _ = try renderer.frame(texture: target, zoom: 0.582, interactive: true, scene: [solo])
        XCTAssertEqual(renderer.lastSelectedMeshLODs[soloID]?.level, 2)
        // Return into deadband (zoom 0.734 => L2 = 2.00 <= 2.3 -> stays level 2).
        _ = try renderer.frame(texture: target, zoom: 0.734, interactive: true, scene: [solo])
        XCTAssertEqual(renderer.lastSelectedMeshLODs[soloID]?.level, 2)
        // Move closer past finer threshold (zoom 1.1 => depth ~= 2.36, L2 = 3.73 > 2.3 -> level 1).
        _ = try renderer.frame(texture: target, zoom: 1.1, interactive: true, scene: [solo])
        XCTAssertEqual(renderer.lastSelectedMeshLODs[soloID]?.level, 1)
    }

    @MainActor func testOriginalQualityFallbackAndIsolatedCapture() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let base = try makeSubdividedBox(subdivisions: 4)
        let coarse = try makeGridMesh(nx: 1, ny: 1, bumpZ: 0) // Visually distinct flat quad
        let (lo, hi) = meshBounds(base)
        let mesh = GaussianRenderer.Mesh(geometry: base, minimum: lo, maximum: hi)

        // Fresh renderer with LOD disabled: matches original.
        let refRenderer = try await GaussianRenderer.empty()
        refRenderer.lodPolicy = .disabled
        let refPixels = try await renderPixels(refRenderer, zoom: 0.5, interactive: false, scene: [mesh])

        // Renderer with coarse LOD installed: interactive draws coarse (different from ref),
        // while interactive: false capture draws original byte-for-byte.
        let lodRenderer = try await GaussianRenderer.empty()
        lodRenderer.lodPolicy = MeshLODPolicy(enabled: true, minimumTrianglesForLOD: 1, maxScreenErrorPixels: 50)
        try lodRenderer.setLODChain(
            MeshSimplifier.Chain(
                originalTriangleCount: base.triangleCount,
                levels: [MeshSimplifier.Level(data: coarse, targetTriangleCount: 2, geometricError: 0.01, buildDurationSeconds: 0)]
            ),
            for: base
        )
        let interactivePixels = try await renderPixels(lodRenderer, zoom: 0.5, interactive: true, scene: [mesh])
        XCTAssertEqual(lodRenderer.lastSelectedMeshLODs[mesh.id]?.level, 1)
        XCTAssertNotEqual(interactivePixels, refPixels)

        let capturePixels = try await renderPixels(lodRenderer, zoom: 0.5, interactive: false, scene: [mesh])
        XCTAssertEqual(capturePixels, refPixels)
        // Capture did not alter interactive hysteresis state.
        XCTAssertEqual(lodRenderer.lastSelectedMeshLODs[mesh.id]?.level, 1)

        // Disabling lodPolicy restores original quality interactively too.
        lodRenderer.lodPolicy = .disabled
        let disabledPixels = try await renderPixels(lodRenderer, zoom: 0.5, interactive: true, scene: [mesh])
        XCTAssertEqual(disabledPixels, refPixels)
    }

    @MainActor func testLODCacheMemoryBudgetEviction() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let renderer = try await GaussianRenderer.empty()
        let meshA = try makeSubdividedBox(subdivisions: 4)
        let meshB = try makeSubdividedBox(subdivisions: 4)
        let lodA = try makeSubdividedBox(subdivisions: 2)
        let lodB = try makeSubdividedBox(subdivisions: 2)
        let oneBytes = lodA.positions.count + lodA.indices.count
        renderer.lodPolicy = MeshLODPolicy(
            enabled: true,
            minimumTrianglesForLOD: 1,
            maxCacheBytes: oneBytes + 64
        )
        let (lo, hi) = meshBounds(meshA)
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 32, height: 32, mipmapped: false)
        desc.usage = .renderTarget
        desc.storageMode = .shared
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: desc))
        _ = try renderer.frame(texture: target, interactive: true, scene: [
            GaussianRenderer.Mesh(geometry: meshA, minimum: lo, maximum: hi),
            GaussianRenderer.Mesh(geometry: meshB, minimum: lo, maximum: hi),
        ])
        try renderer.setLODChain(
            MeshSimplifier.Chain(originalTriangleCount: meshA.triangleCount,
                                 levels: [.init(data: lodA, targetTriangleCount: lodA.triangleCount, geometricError: 0.01, buildDurationSeconds: 0)]),
            for: meshA
        )
        XCTAssertLessThanOrEqual(renderer.cachedMeshLODBytes, oneBytes + 64)
        try renderer.setLODChain(
            MeshSimplifier.Chain(originalTriangleCount: meshB.triangleCount,
                                 levels: [.init(data: lodB, targetTriangleCount: lodB.triangleCount, geometricError: 0.01, buildDurationSeconds: 0)]),
            for: meshB
        )
        // meshA's simplified LOD must have been evicted to stay within maxCacheBytes.
        XCTAssertLessThanOrEqual(renderer.cachedMeshLODBytes, oneBytes + 64)
    }
}
