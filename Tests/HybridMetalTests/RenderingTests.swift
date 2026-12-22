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
