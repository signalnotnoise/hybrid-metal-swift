import Foundation
import Metal
import XCTest
@testable import HybridMetal

final class RenderingTests: XCTestCase {
    func testRejectsIncompleteCloud() {
        XCTAssertThrowsError(try GaussianCloud(xyz: [0,0,0], scaling: [1,1,1], quaternion: [1,0,0,0],
                                               opacity: [1], rgbSH: [0,0,0], shDegree: 1))
    }

    func testRejectsNonPositiveOrNonFiniteScale() {
        for badScale: Float in [0, -0.5, .nan, .infinity] {
            XCTAssertThrowsError(try GaussianCloud(xyz: [0,0,0], scaling: [badScale,1,1], quaternion: [1,0,0,0],
                                                   opacity: [1], rgbSH: [0,0,0], shDegree: 0))
        }
    }

    func testRejectsNonUnitOrNonFiniteQuaternion() {
        for badQuat: [Float] in [[0,0,0,0], [2,0,0,0], [.nan,0,0,0], [.infinity,0,0,0]] {
            XCTAssertThrowsError(try GaussianCloud(xyz: [0,0,0], scaling: [1,1,1], quaternion: badQuat,
                                                   opacity: [1], rgbSH: [0,0,0], shDegree: 0))
        }
    }

    func testRejectsInvalidIndex() {
        let indices: [UInt32] = [0,1,3]
        XCTAssertThrowsError(try TriangleData(positions: Data(count: 36),
                                               indices: indices.withUnsafeBytes { Data($0) }))
    }

    @MainActor private func makeRendererAndTarget(splatCount: Int = 1) async throws
        -> (GaussianRenderer, MTLTexture) {
        let xyz = [Float](repeating: 0, count: splatCount * 3)
        let cloud = try GaussianCloud(xyz: xyz,
                                      scaling: [Float](repeating: 0.25, count: splatCount * 3),
                                      quaternion: (0..<splatCount).flatMap { _ in [Float(1), 0, 0, 0] },
                                      opacity: [Float](repeating: 1, count: splatCount),
                                      rgbSH: (0..<splatCount).flatMap { _ in [Float(2), -2, -2] },
                                      shDegree: 0)
        let renderer = try await GaussianRenderer.prepare(cloud)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
            width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        return (renderer, try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor)))
    }

    @MainActor private func centerPixel(_ renderer: GaussianRenderer, _ target: MTLTexture,
                                        transforms: [GaussianTransform] = []) async throws -> [UInt8] {
        let command = try renderer.frame(texture: target, transforms: transforms)
        await withCheckedContinuation { continuation in
            command.addCompletedHandler { _ in continuation.resume() }
            command.commit()
        }
        if let error = command.error { throw error }
        var pixel = [UInt8](repeating: 0, count: 4)
        target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64, 64, 1, 1), mipmapLevel: 0)
        return pixel
    }

    @MainActor func testRejectsNonPartitioningTransforms() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let (renderer, target) = try await makeRendererAndTarget(splatCount: 2)
        let badPartitions: [[GaussianTransform]] = [
            [GaussianTransform(range: 0..<1)],                                        // gap
            [GaussianTransform(range: 1..<2), GaussianTransform(range: 0..<1)],       // out of order
            [GaussianTransform(range: 0..<2), GaussianTransform(range: 1..<2)],       // overlap
            [GaussianTransform(range: 0..<0), GaussianTransform(range: 0..<2)],       // empty range
            [GaussianTransform(range: 0..<3)],                                        // beyond count
        ]
        for transforms in badPartitions {
            XCTAssertThrowsError(try renderer.frame(texture: target, transforms: transforms))
        }
    }

    @MainActor func testRejectsInvalidTransformValues() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let (renderer, target) = try await makeRendererAndTarget()
        let badTransforms: [GaussianTransform] = [
            GaussianTransform(range: 0..<1, translation: [.nan, 0, 0]),
            GaussianTransform(range: 0..<1, translation: [0, .infinity, 0]),
            GaussianTransform(range: 0..<1, rotation: SIMD4(2, 0, 0, 0)),
            GaussianTransform(range: 0..<1, rotation: SIMD4(.nan, 0, 0, 0)),
            GaussianTransform(range: 0..<1, scale: 0),
            GaussianTransform(range: 0..<1, scale: -1),
            GaussianTransform(range: 0..<1, scale: .nan),
        ]
        for transform in badTransforms {
            XCTAssertThrowsError(try renderer.frame(texture: target, transforms: [transform]))
        }
    }

    @MainActor func testTransformMovesSplatOffCenter() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let (renderer, target) = try await makeRendererAndTarget()
        // BGRA byte 2 is the red channel of the red test splat.
        let staticPixel = try await centerPixel(renderer, target)
        XCTAssertGreaterThan(staticPixel[2], 30)
        let moved = try await centerPixel(renderer, target, transforms: [
            GaussianTransform(range: 0..<1, translation: [5, 0, 0])])
        XCTAssertLessThan(moved[2], 10)
    }

    @MainActor func testTwoRangesMoveIndependently() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        // Two small splats offset sideways from the center (yaw 0 looks along X).
        let cloud = try GaussianCloud(xyz: [0, -0.5, 0, 0, 0.5, 0],
                                      scaling: [0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
                                      quaternion: [1, 0, 0, 0, 1, 0, 0, 0],
                                      opacity: [1, 1], rgbSH: [2, -2, -2, 2, -2, -2], shDegree: 0)
        let renderer2 = try await GaussianRenderer.prepare(cloud)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
            width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        let target2 = try XCTUnwrap(renderer2.device.makeTexture(descriptor: descriptor))
        // Neither splat covers the center statically.
        let staticPixel = try await centerPixel(renderer2, target2)
        XCTAssertLessThan(staticPixel[2], 10)
        // Moving only range 0 into the center lights the center pixel.
        let oneMoved = try await centerPixel(renderer2, target2, transforms: [
            GaussianTransform(range: 0..<1, translation: [0, 0.5, 0]),
            GaussianTransform(range: 1..<2)])
        XCTAssertGreaterThan(oneMoved[2], 30)
        // Moving range 1 onto range 0's static spot leaves the center clear.
        let bothOffCenter = try await centerPixel(renderer2, target2, transforms: [
            GaussianTransform(range: 0..<1),
            GaussianTransform(range: 1..<2, translation: [0, -1, 0])])
        XCTAssertLessThan(bothOffCenter[2], 10)
    }

    @MainActor func testRejectsInvalidFramingBounds() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let (renderer, target) = try await makeRendererAndTarget()
        XCTAssertThrowsError(try renderer.frame(texture: target,
                                                framingBounds: ([.nan, 0, 0], [1, 1, 1])))
        XCTAssertThrowsError(try renderer.frame(texture: target,
                                                framingBounds: ([2, 0, 0], [1, 1, 1])))
    }

    @MainActor func testFramingBoundsShiftFraming() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let (renderer, target) = try await makeRendererAndTarget()
        // Framing centered on the splat keeps it on the center pixel.
        let centered = try renderer.frame(texture: target,
                                          framingBounds: ([-1, -1, -1], [1, 1, 1]))
        await withCheckedContinuation { continuation in
            centered.addCompletedHandler { _ in continuation.resume() }
            centered.commit()
        }
        var pixel = [UInt8](repeating: 0, count: 4)
        target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64, 64, 1, 1), mipmapLevel: 0)
        XCTAssertGreaterThan(pixel[2], 30)
        // Framing centered 5 units sideways in Y leaves the center clear.
        let shifted = try renderer.frame(texture: target,
                                         framingBounds: ([-1, 4, -1], [1, 6, 1]))
        await withCheckedContinuation { continuation in
            shifted.addCompletedHandler { _ in continuation.resume() }
            shifted.commit()
        }
        target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64, 64, 1, 1), mipmapLevel: 0)
        XCTAssertLessThan(pixel[2], 10)
    }

    @MainActor func testAnimatedStationaryReuseAndMove() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let (renderer, target) = try await makeRendererAndTarget()
        let identity = [GaussianTransform(range: 0..<1)]
        func render(_ transforms: [GaussianTransform]) async throws -> [UInt8] {
            let command = try renderer.frame(texture: target, interactive: true,
                                             transforms: transforms, animated: true)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var pixel = [UInt8](repeating: 0, count: 4)
            target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64, 64, 1, 1), mipmapLevel: 0)
            return pixel
        }
        // First frame populates the stationary projection cache, second hits it.
        let first = try await render(identity)
        XCTAssertGreaterThan(first[2], 30)
        let second = try await render(identity)
        XCTAssertGreaterThan(second[2], 30)
        // A changed transform re-projects and moves the splat off-center.
        let moved = try await render([GaussianTransform(range: 0..<1, translation: [5, 0, 0])])
        XCTAssertLessThan(moved[2], 10)
    }

    // Cloud whose bounds give radius 1, with one test splat at the center;
    // its projected axis is controlled by `centerScale` (see LOD tests).
    @MainActor private func lodRenderer(centerScale: Float, centerOpacity: Float) async throws
        -> (GaussianRenderer, MTLTexture) {
        let cloud = try GaussianCloud(
            xyz: [0, -0.5, 0, 0, 0.5, 0, 0, 0, 0],
            scaling: [0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
                      centerScale, centerScale, centerScale],
            quaternion: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
            opacity: [0.3, 0.3, centerOpacity],
            rgbSH: [0, 0, 0, 0, 0, 0, 2, -2, -2], shDegree: 0)
        let renderer = try await GaussianRenderer.prepare(cloud)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
            width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        return (renderer, try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor)))
    }

    @MainActor private func animatedCenterPixel(_ renderer: GaussianRenderer,
                                                _ target: MTLTexture) async throws -> [UInt8] {
        let command = try renderer.frame(texture: target, interactive: true,
                                         transforms: [GaussianTransform(range: 0..<3)],
                                         animated: true)
        await withCheckedContinuation { continuation in
            command.addCompletedHandler { _ in continuation.resume() }
            command.commit()
        }
        if let error = command.error { throw error }
        var pixel = [UInt8](repeating: 0, count: 4)
        target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64, 64, 1, 1), mipmapLevel: 0)
        return pixel
    }

    @MainActor func testAnimatedLODKepsHighOpacitySmallSplat() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        // Projected axis ~= sqrt((0.0043 * 109)^2 + 0.3) ~= 0.72 px, below
        // the 0.8 px main-view threshold, but opacity 1 (>= 0.75 floor)
        // must be kept (coverage-preserving).
        let (renderer, target) = try await lodRenderer(centerScale: 0.0043, centerOpacity: 1)
        let pixel = try await animatedCenterPixel(renderer, target)
        XCTAssertGreaterThan(pixel[2], 30)
    }

    @MainActor func testAnimatedForegroundPreservesSubpixelCoverage() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        // 24 overlapping semi-translucent sub-pixel splats (~0.72 px projected
        // axis, opacities 0.4 and 0.6) plus two corner bounds splats. With
        // slot-0 LOD disabled during animation, foreground coverage must match
        // the full-quality static render without eroding armor-like layers.
        let count = 26
        var xyz: [Float] = [0, -0.5, 0, 0, 0.5, 0]
        var scaling: [Float] = [0.005, 0.005, 0.005, 0.005, 0.005, 0.005]
        var quaternion: [Float] = [1, 0, 0, 0, 1, 0, 0, 0]
        var opacity: [Float] = [0.3, 0.3]
        var rgbSH: [Float] = [0, 0, 0, 0, 0, 0]
        for i in 0..<(count - 2) {
            xyz.append(contentsOf: [0, 0, 0])
            scaling.append(contentsOf: [0.0043, 0.0043, 0.0043])
            quaternion.append(contentsOf: [1, 0, 0, 0])
            opacity.append(i.isMultiple(of: 2) ? 0.4 : 0.6)
            rgbSH.append(contentsOf: [2, -2, -2])
        }
        let cloud = try GaussianCloud(xyz: xyz, scaling: scaling, quaternion: quaternion,
                                      opacity: opacity, rgbSH: rgbSH, shDegree: 0)
        let renderer = try await GaussianRenderer.prepare(cloud)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
            width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor))
        let ranges = [GaussianTransform(range: 0..<count)]
        func sample(interactive: Bool, animated: Bool) async throws -> [UInt8] {
            let command = try renderer.frame(texture: target, interactive: interactive,
                                             transforms: ranges, animated: animated)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var pixel = [UInt8](repeating: 0, count: 4)
            target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64, 64, 1, 1), mipmapLevel: 0)
            return pixel
        }
        let full = try await sample(interactive: false, animated: false)
        let animated = try await sample(interactive: true, animated: true)
        XCTAssertGreaterThan(full[2], 200)
        XCTAssertEqual(animated, full)
    }

    @MainActor func testAnimatedGroundShadowOverdrawSaturationParity() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        // 218 stacked shadow casters saturate the interior ground pixel past
        // SHADOW_SAT, while 2 offset casters exercise an unsaturated soft edge.
        let count = 220
        var xyz = [Float]()
        var scaling = [Float]()
        var quaternion = [Float]()
        var opacity = [Float]()
        var rgbSH = [Float]()
        for i in 0..<count {
            let isEdge = i >= count - 2
            xyz.append(contentsOf: isEdge ? [0, 0.38, 0] : [0, 0, 0])
            let s: Float = isEdge ? 0.14 : 0.25
            scaling.append(contentsOf: [s, s, s])
            quaternion.append(contentsOf: [1, 0, 0, 0])
            opacity.append(isEdge ? 0.6 : 1.0)
            rgbSH.append(contentsOf: [2, -2, -2])
        }
        let cloud = try GaussianCloud(xyz: xyz, scaling: scaling, quaternion: quaternion,
                                      opacity: opacity, rgbSH: rgbSH, shDegree: 0)
        let renderer = try await GaussianRenderer.prepare(cloud)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
            width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor))
        func render(hidden: Bool, animated: Bool) async throws -> [UInt8] {
            let shift: SIMD3<Float> = hidden ? [0, 100, 0] : .zero
            let transforms = [GaussianTransform(range: 0..<(count - 2), translation: shift),
                              GaussianTransform(range: (count - 2)..<count, translation: shift)]
            let command = try renderer.frame(texture: target, skybox: true, surface: .ground,
                lightStrength: 1, hour: 12, interactive: true, transforms: transforms,
                framingBounds: ([-1, -1, -1], [1, 1, 1]), animated: animated)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var bytes = [UInt8](repeating: 0, count: 129 * 129 * 4)
            target.getBytes(&bytes, bytesPerRow: 129 * 4,
                            from: MTLRegionMake2D(0, 0, 129, 129), mipmapLevel: 0)
            return bytes
        }
        func red(_ bytes: [UInt8], _ x: Int, _ y: Int) -> Int { Int(bytes[(y * 129 + x) * 4 + 2]) }
        let animShadow = try await render(hidden: false, animated: true)
        let refShadow = try await render(hidden: false, animated: false)
        let clear = try await render(hidden: true, animated: true)
        // Saturated interior pixel matches static reference tightly and clears cleanly.
        XCTAssertGreaterThan(red(clear, 43, 95), red(animShadow, 43, 95) + 10)
        XCTAssertLessThanOrEqual(abs(red(animShadow, 43, 95) - red(refShadow, 43, 95)), 10)
        // At least one soft ground-shadow edge pixel from the offset casters is preserved.
        var foundEdge = false
        for y in 80..<115 {
            for x in 15..<110 {
                let deltaRef = red(clear, x, y) - red(refShadow, x, y)
                if deltaRef >= 15 && deltaRef <= 90 {
                    foundEdge = true
                    XCTAssertLessThanOrEqual(abs(red(animShadow, x, y) - red(refShadow, x, y)), 25)
                    break
                }
            }
            if foundEdge { break }
        }
        XCTAssertTrue(foundEdge)
    }

    @MainActor func testSIMDBinCoalescingMixedBins() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        // 40 splats (> 1 SIMD group) mixing shared depth bins and interleaved
        // front-red (+X) vs back-blue (-X) bins so both coalescing loops run.
        let count = 40
        var xyz = [Float]()
        var scaling = [Float]()
        var quaternion = [Float]()
        var opacity = [Float]()
        var rgbSH = [Float]()
        for i in 0..<count {
            let isFrontRed = i.isMultiple(of: 2)
            let jitter = Float(i / 4) * 0.01
            xyz.append(contentsOf: isFrontRed ? [0.25 + jitter, 0, 0] : [-0.25 - jitter, 0, 0])
            scaling.append(contentsOf: [0.2, 0.2, 0.2])
            quaternion.append(contentsOf: [1, 0, 0, 0])
            opacity.append(1)
            rgbSH.append(contentsOf: isFrontRed ? [2, -2, -2] : [-2, -2, 2])
        }
        let cloud = try GaussianCloud(xyz: xyz, scaling: scaling, quaternion: quaternion,
                                      opacity: opacity, rgbSH: rgbSH, shDegree: 0)
        let renderer = try await GaussianRenderer.prepare(cloud)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
            width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor))
        for yaw: Float in [0, .pi] {
            let command = try renderer.frame(texture: target, yaw: yaw, interactive: true,
                                             transforms: [GaussianTransform(range: 0..<20),
                                                          GaussianTransform(range: 20..<count)],
                                             animated: true)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var pixel = [UInt8](repeating: 0, count: 4)
            target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64, 64, 1, 1), mipmapLevel: 0)
            if yaw == 0 {
                XCTAssertGreaterThan(pixel[2], 180)
                XCTAssertLessThan(pixel[0], 20)
            } else {
                XCTAssertGreaterThan(pixel[0], 180)
                XCTAssertLessThan(pixel[2], 20)
            }
        }
    }

    @MainActor func testPersistentViewportTargets() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let (renderer, target) = try await makeRendererAndTarget()
        func render(_ output: MTLTexture, _ surface: Surface, offset: Float = 0,
                    interactive: Bool = true, animated: Bool = true) async throws -> [UInt8] {
            let transform = GaussianTransform(range: 0..<1, translation: [0, offset, 0])
            let command = try renderer.frame(texture: output, pitch: 0.35, skybox: true,
                surface: surface, hour: 12, interactive: interactive, transforms: [transform],
                framingBounds: ([-1,-1,-1], [1,1,1]), animated: animated)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var bytes = [UInt8](repeating: 0, count: output.width * output.height * 4)
            output.getBytes(&bytes, bytesPerRow: output.width * 4,
                            from: MTLRegionMake2D(0, 0, output.width, output.height), mipmapLevel: 0)
            return bytes
        }
        let water = try await render(target, .water)
        let ids = renderer.viewportTextureIDs
        XCTAssertEqual(Set(ids).count, 2)
        let ground = try await render(target, .ground)
        let moved = try await render(target, .ground, offset: 0.6)
        XCTAssertNotEqual(ground, moved)
        XCTAssertEqual(renderer.viewportTextureIDs, ids)
        let restored = try await render(target, .water)
        XCTAssertEqual(restored, water)
        _ = try await render(target, .sand, offset: -0.5, interactive: false)
        XCTAssertEqual(renderer.viewportTextureIDs, ids)
        let cached = try await render(target, .water)
        XCTAssertEqual(cached, water)
        _ = try await render(target, .ground, animated: false)
        XCTAssertEqual(renderer.viewportTextureIDs.first, ids.first)
        XCTAssertNotEqual(renderer.viewportTextureIDs.last, ids.last)

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
            width: 1, height: 1, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = .renderTarget
        let tiny = try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor))
        _ = try await render(tiny, .sky)
        let skyIDs = renderer.viewportTextureIDs
        XCTAssertNotEqual(skyIDs.first, ids.first)
        XCTAssertEqual(Set(skyIDs).count, 1)
        _ = try await render(tiny, .ground)
        XCTAssertEqual(Set(renderer.viewportTextureIDs).count, 2)
        renderer.discardViewportCache()
        XCTAssertTrue(renderer.viewportTextureIDs.isEmpty)
    }

    @MainActor func testAnimatedGroundShadowCompaction() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let (renderer, target) = try await makeRendererAndTarget(splatCount: 35)
        // At noon the shadow lands below and to the left of the red caster.
        // Two ranges exercise a partial SIMD group and a nonzero base offset.
        func sample(_ surface: Surface, visible: Bool, animated: Bool = true) async throws -> Int {
            let hidden = SIMD3<Float>(0, 100, 0)
            let transforms = [GaussianTransform(range: 0..<33, translation: hidden),
                              GaussianTransform(range: 33..<35, translation: visible ? .zero : hidden)]
            let command = try renderer.frame(texture: target, skybox: true, surface: surface,
                lightStrength: 1, hour: 12, interactive: true, transforms: transforms,
                framingBounds: ([-1,-1,-1], [1,1,1]), animated: animated)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var pixel = [UInt8](repeating: 0, count: 4)
            target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(43, 95, 1, 1), mipmapLevel: 0)
            return Int(pixel[2])
        }
        for surface in [Surface.ground, .grass, .sand] {
            let shadow = try await sample(surface, visible: true)
            let clear = try await sample(surface, visible: false)
            XCTAssertGreaterThan(clear, shadow + 10)
            let reference = try await sample(surface, visible: true, animated: false)
            XCTAssertLessThanOrEqual(abs(shadow - reference), 10)
            _ = try await sample(.water, visible: true)
            let resumed = try await sample(surface, visible: true)
            XCTAssertEqual(resumed, shadow)
        }
    }

    @MainActor func testAnimatedWaterReflectionRenders() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let (renderer, target) = try await makeRendererAndTarget()
        // Frames 2-3 reuse the frame-1 water reflection (transform-only
        // changes, same camera); the yaw change on the last frame must
        // force a fresh reflection render. All must complete cleanly.
        for (index, translation) in [Float(0), 0.1, 0.2, 0.3].enumerated() {
            let command = try renderer.frame(texture: target, yaw: index == 3 ? 0.4 : 0,
                                             skybox: true, surface: .water,
                                             interactive: true,
                                             transforms: [GaussianTransform(range: 0..<1,
                                                                            translation: [translation, 0, 0])],
                                             animated: true)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
        }
    }

    @MainActor func testAnimatedResumeAfterCaptureReprojects() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let (renderer, target) = try await makeRendererAndTarget()
        func render(interactive: Bool, animated: Bool,
                    transforms: [GaussianTransform]) async throws -> [UInt8] {
            let command = try renderer.frame(texture: target, interactive: interactive,
                                             transforms: transforms, animated: animated)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var pixel = [UInt8](repeating: 0, count: 4)
            target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64, 64, 1, 1), mipmapLevel: 0)
            return pixel
        }
        let identity = [GaussianTransform(range: 0..<1)]
        // Populate the stationary projection cache.
        let first = try await render(interactive: true, animated: true, transforms: identity)
        XCTAssertGreaterThan(first[2], 30)
        // A non-optimized inspection capture overwrites the shared projected
        // buffer with the splat moved away.
        let capture = try await render(interactive: false, animated: false,
                                       transforms: [GaussianTransform(range: 0..<1, translation: [5, 0, 0])])
        XCTAssertLessThan(capture[2], 10)
        // Resuming animation with the original transform must re-project,
        // not reuse the capture's projected data.
        let resumed = try await render(interactive: true, animated: true, transforms: identity)
        XCTAssertGreaterThan(resumed[2], 30)
    }

    @MainActor func testPauseRestoresFullQualityLayers() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let identity = [GaussianTransform(range: 0..<1)]
        func render(_ renderer: GaussianRenderer, _ target: MTLTexture,
                    animated: Bool) async throws -> [UInt8] {
            let command = try renderer.frame(texture: target, skybox: true, surface: .water,
                                             interactive: true, transforms: identity,
                                             animated: animated)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var bytes = [UInt8](repeating: 0, count: 129 * 129 * 4)
            target.getBytes(&bytes, bytesPerRow: 129 * 4,
                            from: MTLRegionMake2D(0, 0, 129, 129), mipmapLevel: 0)
            return bytes
        }
        // Renderer A: animated frame, then a paused (non-animated) frame.
        let (rendererA, targetA) = try await makeRendererAndTarget()
        _ = try await render(rendererA, targetA, animated: true)
        let paused = try await render(rendererA, targetA, animated: false)
        // Renderer B: only the paused-quality frame. The paused frame must
        // match it exactly, not reuse the animated quarter-resolution layers.
        let (rendererB, targetB) = try await makeRendererAndTarget()
        let fresh = try await render(rendererB, targetB, animated: false)
        XCTAssertEqual(paused, fresh)
    }

    @MainActor func testMixedDepthAndOrbit() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let cloud = try GaussianCloud(xyz: [0,0,0], scaling: [0.25,0.25,0.25], quaternion: [1,0,0,0],
                                      opacity: [1], rgbSH: [2,-2,-2], shDegree: 0)
        let renderer = try await GaussianRenderer.prepare(cloud)
        let vertices: [Float] = [0.5,-1,-1, 0.5,1,-1, 0.5,0,1]
        let indices: [UInt32] = [0,1,2]
        let geometry = try TriangleData(positions: vertices.withUnsafeBytes { Data($0) },
                                        indices: indices.withUnsafeBytes { Data($0) })
        let mesh = GaussianRenderer.Mesh(geometry: geometry, minimum: [0.5,-1,-1], maximum: [0.5,1,1])
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
            width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor))
        // Both triangle-only and mixed scenes must support animated shadows.
        let empty = try await GaussianRenderer.empty()
        for source in [empty, renderer] {
            let command = try source.frame(texture: target, skybox: true, surface: .ground,
                                           interactive: true, scene: [mesh], animated: true)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
        }
        let targets = renderer.viewportTextureIDs
        XCTAssertEqual(Set(targets).count, 4)
        let orbit = try renderer.frame(texture: target, yaw: 0.3, skybox: true,
                                       interactive: true, scene: [mesh], animated: true)
        await withCheckedContinuation { continuation in
            orbit.addCompletedHandler { _ in continuation.resume() }
            orbit.commit()
        }
        if let error = orbit.error { throw error }
        XCTAssertEqual(renderer.viewportTextureIDs, targets)
        for yaw: Float in [0, .pi] {
            let command = try renderer.frame(texture: target, yaw: yaw, skybox: true, scene: [mesh])
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var pixel = [UInt8](repeating: 0, count: 4)
            target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64,64,1,1), mipmapLevel: 0)
            if yaw == 0 {
                XCTAssertGreaterThan(pixel[0], 30)
            } else {
                XCTAssertLessThan(pixel[0], 10)
                XCTAssertGreaterThan(pixel[2], 120)
            }
        }
    }

    @MainActor func testDepthSortingOutsideFramingRadius() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        // Index 0 is red and closer (+0.2); index 1 is blue and farther (-0.2).
        // Under the old radius-clamped linear bin mapping, translating both
        // beyond ±framingRadius collapsed them into one bin so blue (higher
        // index) overwrote red. With zoom 0.3, camera distance is ~15.01 so
        // both +5 and -5 stay in front of the camera yet outside ±1.732.
        let cloud = try GaussianCloud(
            xyz: [0.2, 0, 0, -0.2, 0, 0],
            scaling: [0.6, 0.6, 0.6, 0.6, 0.6, 0.6],
            quaternion: [1, 0, 0, 0, 1, 0, 0, 0],
            opacity: [1, 1],
            rgbSH: [2, -2, -2, -2, -2, 2],
            shDegree: 0
        )
        let renderer = try await GaussianRenderer.prepare(cloud)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor))
        let framing: (SIMD3<Float>, SIMD3<Float>) = ([-1, -1, -1], [1, 1, 1])
        for offsetX: Float in [5, -5] {
            let transforms = [
                GaussianTransform(range: 0..<1, translation: [offsetX, 0, 0]),
                GaussianTransform(range: 1..<2, translation: [offsetX, 0, 0]),
            ]
            for (interactive, animated) in [(false, false), (true, true)] {
                let command = try renderer.frame(
                    texture: target, zoom: 0.3, interactive: interactive,
                    transforms: transforms, framingBounds: framing, animated: animated
                )
                await withCheckedContinuation { continuation in
                    command.addCompletedHandler { _ in continuation.resume() }
                    command.commit()
                }
                if let error = command.error { throw error }
                var pixel = [UInt8](repeating: 0, count: 4)
                target.getBytes(&pixel, bytesPerRow: 4, from: MTLRegionMake2D(64, 64, 1, 1), mipmapLevel: 0)
                XCTAssertGreaterThan(pixel[2], 200, "offsetX=\(offsetX) animated=\(animated)")
                XCTAssertLessThan(pixel[0], 20, "offsetX=\(offsetX) animated=\(animated)")
            }
        }
    }

    @MainActor func testPrepareMultipleCloudsMatchesConcatenatedCloud() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let cloudA = try GaussianCloud(
            xyz: [0.25, -0.1, 0],
            scaling: [0.2, 0.25, 0.2],
            quaternion: [1, 0, 0, 0],
            opacity: [0.9],
            rgbSH: [2, -2, -2, 0.2, 0, 0, 0, 0.1, 0, -0.3, 0, 0],
            shDegree: 1
        )
        let cloudB = try GaussianCloud(
            xyz: [-0.25, 0.1, 0.05],
            scaling: [0.22, 0.2, 0.2],
            quaternion: [1, 0, 0, 0],
            opacity: [0.8],
            rgbSH: [-2, -2, 2, -0.1, 0.1, 0, 0, 0, 0.2, 0.2, 0, 0],
            shDegree: 1
        )
        let combined = try GaussianCloud(
            xyz: cloudA.xyz + cloudB.xyz,
            scaling: cloudA.scaling + cloudB.scaling,
            quaternion: cloudA.quaternion + cloudB.quaternion,
            opacity: cloudA.opacity + cloudB.opacity,
            rgbSH: cloudA.rgbSH + cloudB.rgbSH,
            shDegree: 1
        )
        let multi = try await GaussianRenderer.prepare([cloudA, cloudB])
        let single = try await GaussianRenderer.prepare(combined)
        XCTAssertEqual(multi.minimum, single.minimum)
        XCTAssertEqual(multi.maximum, single.maximum)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        let targetMulti = try XCTUnwrap(multi.device.makeTexture(descriptor: descriptor))
        let targetSingle = try XCTUnwrap(single.device.makeTexture(descriptor: descriptor))
        func render(_ renderer: GaussianRenderer, _ target: MTLTexture,
                    transforms: [GaussianTransform]) async throws -> [UInt8] {
            let command = try renderer.frame(texture: target, transforms: transforms)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var bytes = [UInt8](repeating: 0, count: 129 * 129 * 4)
            target.getBytes(&bytes, bytesPerRow: 129 * 4,
                            from: MTLRegionMake2D(0, 0, 129, 129), mipmapLevel: 0)
            return bytes
        }
        let staticMulti = try await render(multi, targetMulti, transforms: [])
        let staticSingle = try await render(single, targetSingle, transforms: [])
        XCTAssertEqual(staticMulti, staticSingle)
        let moved = [
            GaussianTransform(range: 0..<1, translation: [0, 0.2, 0]),
            GaussianTransform(range: 1..<2, translation: [0, -0.2, 0]),
        ]
        let movedMulti = try await render(multi, targetMulti, transforms: moved)
        let movedSingle = try await render(single, targetSingle, transforms: moved)
        XCTAssertEqual(movedMulti, movedSingle)
    }

    @MainActor func testPrepareMultipleCloudsRejectsEmptyAndMismatchedSHDegree() async throws {
        do {
            _ = try await GaussianRenderer.prepare([])
            XCTFail("Expected empty clouds array to throw")
        } catch is GaussianRenderer.Failure {}
        let deg0 = try GaussianCloud(
            xyz: [0, 0, 0], scaling: [0.1, 0.1, 0.1], quaternion: [1, 0, 0, 0],
            opacity: [1], rgbSH: [0, 0, 0], shDegree: 0
        )
        let deg1 = try GaussianCloud(
            xyz: [0, 0, 0], scaling: [0.1, 0.1, 0.1], quaternion: [1, 0, 0, 0],
            opacity: [1], rgbSH: [Float](repeating: 0, count: 12), shDegree: 1
        )
        do {
            _ = try await GaussianRenderer.prepare([deg0, deg1])
            XCTFail("Expected mismatched shDegree to throw")
        } catch is GaussianRenderer.Failure {}
    }

    @MainActor func testHalfPrecisionSHUploadMatchesDegree3AndClampsExtremeValues() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        var shDeg3 = [Float](repeating: 0, count: 48)
        shDeg3[0] = 2
        shDeg3[1] = -2
        shDeg3[2] = -2
        let cloudDeg3 = try GaussianCloud(
            xyz: [0, 0, 0], scaling: [0.25, 0.25, 0.25], quaternion: [1, 0, 0, 0],
            opacity: [1], rgbSH: shDeg3, shDegree: 3
        )
        let rendererDeg3 = try await GaussianRenderer.prepare(cloudDeg3)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        let target = try XCTUnwrap(rendererDeg3.device.makeTexture(descriptor: descriptor))
        let deg3Pixel = try await centerPixel(rendererDeg3, target)
        XCTAssertGreaterThan(deg3Pixel[2], 200)
        XCTAssertLessThan(deg3Pixel[0], 20)

        let extreme = try GaussianCloud(
            xyz: [0, 0, 0], scaling: [0.25, 0.25, 0.25], quaternion: [1, 0, 0, 0],
            opacity: [1], rgbSH: [1e10, -1e10, -1e10], shDegree: 0
        )
        let rendererExtreme = try await GaussianRenderer.prepare(extreme)
        let targetExtreme = try XCTUnwrap(rendererExtreme.device.makeTexture(descriptor: descriptor))
        let extremePixel = try await centerPixel(rendererExtreme, targetExtreme)
        XCTAssertGreaterThan(extremePixel[2], 200)
        XCTAssertLessThan(extremePixel[0], 20)
    }

    @MainActor func testAnimatedOcclusionCompactionPreservesCoverageAndOrder() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        var xyz = [Float]()
        var scaling = [Float]()
        var quaternion = [Float]()
        var opacity = [Float]()
        var rgbSH = [Float]()
        // 40 front-red splats (opacity 0.7), 40 back-blue splats (opacity 1.0).
        for _ in 0..<40 {
            xyz.append(contentsOf: [0.25, 0, 0])
            scaling.append(contentsOf: [0.2, 0.2, 0.2])
            quaternion.append(contentsOf: [1, 0, 0, 0])
            opacity.append(0.7)
            rgbSH.append(contentsOf: [2, -2, -2])
        }
        for _ in 0..<40 {
            xyz.append(contentsOf: [-0.25, 0, 0])
            scaling.append(contentsOf: [0.2, 0.2, 0.2])
            quaternion.append(contentsOf: [1, 0, 0, 0])
            opacity.append(1.0)
            rgbSH.append(contentsOf: [-2, -2, 2])
        }
        // 2 offset translucent green edge splats + 2 bounds corner splats.
        for _ in 0..<2 {
            xyz.append(contentsOf: [0, 0.72, 0])
            scaling.append(contentsOf: [0.12, 0.12, 0.12])
            quaternion.append(contentsOf: [1, 0, 0, 0])
            opacity.append(0.4)
            rgbSH.append(contentsOf: [-2, 2, -2])
        }
        for sign: Float in [-1, 1] {
            xyz.append(contentsOf: [0, sign * 0.9, 0])
            scaling.append(contentsOf: [0.01, 0.01, 0.01])
            quaternion.append(contentsOf: [1, 0, 0, 0])
            opacity.append(0.0)
            rgbSH.append(contentsOf: [0, 0, 0])
        }
        let cloud = try GaussianCloud(xyz: xyz, scaling: scaling, quaternion: quaternion,
                                      opacity: opacity, rgbSH: rgbSH, shDegree: 0)
        let renderer = try await GaussianRenderer.prepare(cloud)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 129, height: 129, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor))
        func renderFrame(yaw: Float, interactive: Bool, animated: Bool) async throws -> [UInt8] {
            let command = try renderer.frame(
                texture: target, yaw: yaw, interactive: interactive, animated: animated)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var bytes = [UInt8](repeating: 0, count: 129 * 129 * 4)
            target.getBytes(&bytes, bytesPerRow: 129 * 4,
                            from: MTLRegionMake2D(0, 0, 129, 129), mipmapLevel: 0)
            return bytes
        }
        func checkParity(at yaw: Float) async throws {
            let full = try await renderFrame(yaw: yaw, interactive: false, animated: false)
            let anim = try await renderFrame(yaw: yaw, interactive: true, animated: true)
            let center = (64 * 129 + 64) * 4
            for c in 0..<4 {
                XCTAssertLessThanOrEqual(abs(Int(anim[center + c]) - Int(full[center + c])), 1)
            }
            if yaw == 0 {
                XCTAssertGreaterThan(anim[center + 2], 200)
                XCTAssertLessThan(anim[center], 20)
            } else {
                XCTAssertGreaterThan(anim[center], 200)
                XCTAssertLessThan(anim[center + 2], 20)
            }
            // Locate strongest translucent green edge pixel in static render.
            var bestIdx = -1
            var bestScore = -1
            for y in 0..<129 {
                for x in 0..<129 {
                    let i = (y * 129 + x) * 4
                    let score = Int(full[i + 1]) - max(Int(full[i]), Int(full[i + 2]))
                    if score > bestScore {
                        bestScore = score
                        bestIdx = i
                    }
                }
            }
            XCTAssertGreaterThan(bestScore, 80)
            for c in 0..<4 {
                XCTAssertLessThanOrEqual(abs(Int(anim[bestIdx + c]) - Int(full[bestIdx + c])), 1)
            }
        }
        try await checkParity(at: 0)
        try await checkParity(at: .pi)
        renderer.discardViewportCache()
        try await checkParity(at: 0)

        // Mixed front-bright / slightly-behind-dark dense stack inside the
        // same closest depth slice (slice 0): all 12 bright and 40 dark splats
        // land in the top 1/8 of 452 visible splats. Under a racy single-pass
        // slice kernel, dark splats could saturate and cull front bright ones.
        var mixXYZ = [Float]()
        var mixScale = [Float]()
        var mixQuat = [Float]()
        var mixOpacity = [Float]()
        var mixSH = [Float]()
        for _ in 0..<12 {
            mixXYZ.append(contentsOf: [0.252, 0, 0])
            mixScale.append(contentsOf: [0.2, 0.2, 0.2])
            mixQuat.append(contentsOf: [1, 0, 0, 0])
            mixOpacity.append(0.95)
            mixSH.append(contentsOf: [2, 2, 2])
        }
        for _ in 0..<40 {
            mixXYZ.append(contentsOf: [0.249, 0, 0])
            mixScale.append(contentsOf: [0.2, 0.2, 0.2])
            mixQuat.append(contentsOf: [1, 0, 0, 0])
            mixOpacity.append(1.0)
            mixSH.append(contentsOf: [-2, -2, -2])
        }
        for _ in 0..<400 {
            mixXYZ.append(contentsOf: [-0.25, 0, 0])
            mixScale.append(contentsOf: [0.2, 0.2, 0.2])
            mixQuat.append(contentsOf: [1, 0, 0, 0])
            mixOpacity.append(1.0)
            mixSH.append(contentsOf: [-2, -2, 2])
        }
        let mixCloud = try GaussianCloud(xyz: mixXYZ, scaling: mixScale, quaternion: mixQuat,
                                         opacity: mixOpacity, rgbSH: mixSH, shDegree: 0)
        let mixRenderer = try await GaussianRenderer.prepare(mixCloud)
        let mixTarget = try XCTUnwrap(mixRenderer.device.makeTexture(descriptor: descriptor))
        func renderMix(interactive: Bool, animated: Bool) async throws -> [UInt8] {
            let command = try mixRenderer.frame(
                texture: mixTarget, yaw: 0, interactive: interactive, animated: animated)
            await withCheckedContinuation { continuation in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            if let error = command.error { throw error }
            var bytes = [UInt8](repeating: 0, count: 129 * 129 * 4)
            mixTarget.getBytes(&bytes, bytesPerRow: 129 * 4,
                               from: MTLRegionMake2D(0, 0, 129, 129), mipmapLevel: 0)
            return bytes
        }
        let mixFull = try await renderMix(interactive: false, animated: false)
        let mixAnim = try await renderMix(interactive: true, animated: true)
        var maxDiff = 0
        for i in 0..<mixFull.count {
            maxDiff = max(maxDiff, abs(Int(mixAnim[i]) - Int(mixFull[i])))
        }
        XCTAssertLessThanOrEqual(maxDiff, 1)
        let mixCenter = (64 * 129 + 64) * 4
        for c in 0..<3 {
            XCTAssertGreaterThan(mixAnim[mixCenter + c], 200)
        }
    }
}
