import Foundation
import Metal
import XCTest
import HybridMetal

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

    @MainActor func testAnimatedLODCullsLowOpacityTinySplat() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        // Same 0.72 px projected axis with opacity 0.6: below the 0.75
        // opacity floor, so the compromise LOD culls it in animated mode
        // (the previous 0.5 floor would have kept it; unculled it would
        // tint the center to ~150).
        let (renderer, target) = try await lodRenderer(centerScale: 0.0043, centerOpacity: 0.6)
        let pixel = try await animatedCenterPixel(renderer, target)
        XCTAssertLessThan(pixel[2], 10)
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
}
