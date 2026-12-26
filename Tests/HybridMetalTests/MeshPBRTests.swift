import CoreGraphics
import Foundation
import ImageIO
import Metal
import simd
import UniformTypeIdentifiers
import XCTest
@testable import HybridMetal

final class MeshPBRTests: XCTestCase {
    // MARK: - Helpers

    private func packFloats(_ values: [Float]) -> Data {
        values.withUnsafeBytes { Data($0) }
    }

    private func packUInt32(_ values: [UInt32]) -> Data {
        values.withUnsafeBytes { Data($0) }
    }

    /// Encodes tightly packed 8-bit RGB (`hasAlpha = false`) or straight RGBA
    /// (`hasAlpha = true`) top-down rows into a PNG matching `TriangleData`'s
    /// color-type 2 / 6 validation rules.
    private func makePNG(width: Int, height: Int, hasAlpha: Bool, pixels: [UInt8]) throws -> Data {
        let bpp = hasAlpha ? 4 : 3
        XCTAssertEqual(pixels.count, width * height * bpp)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        let alphaInfo: CGImageAlphaInfo = hasAlpha ? .last : .none
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        let image = try XCTUnwrap(CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: bpp * 8,
            bytesPerRow: width * bpp,
            space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: alphaInfo.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ))
        let out = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return out as Data
    }

    /// Encodes an 8-bit grayscale PNG (color type 0) to verify rejection.
    private func makeGrayscalePNG(width: Int, height: Int, value: UInt8) throws -> Data {
        let pixels = [UInt8](repeating: value, count: width * height)
        let colorSpace = CGColorSpaceCreateDeviceGray()
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        let image = try XCTUnwrap(CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 8,
            bytesPerRow: width,
            space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ))
        let out = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return out as Data
    }

    /// Builds a camera-facing quad in the YZ plane at `x` with `+U = +Y` (right),
    /// `+V = +Z` (up), and outward normal `(+1, 0, 0)` toward the `yaw = 0` camera.
    private func makeQuad(
        x: Float = 0,
        halfSize s: Float = 1,
        centerY: Float = 0,
        centerZ: Float = 0,
        color: SIMD4<Float>? = nil,
        opacity: Float? = nil,
        metallic: Float? = nil,
        roughness: Float? = nil,
        occlusion: Float? = nil,
        emissive: SIMD3<Float>? = nil,
        withNormals: Bool = true,
        withUVs: Bool = false,
        faceVaryingUVs: Bool = false,
        uvTop: Float = 1,
        uvBottom: Float = 0,
        materials: [TriangleMaterial]? = nil,
        textures: [Data] = []
    ) throws -> TriangleData {
        let positions: [Float] = [
            x, centerY - s, centerZ - s, // 0: bottom-left
            x, centerY + s, centerZ - s, // 1: bottom-right
            x, centerY + s, centerZ + s, // 2: top-right
            x, centerY - s, centerZ + s, // 3: top-left
        ]
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3]
        let colors = color.map { c in packFloats((0..<4).flatMap { _ in [c.x, c.y, c.z, c.w] }) }
        let normals = withNormals ? packFloats((0..<4).flatMap { _ in [1, 0, 0] }) : nil
        let uvs: TriangleData.UVs?
        if faceVaryingUVs {
            uvs = .faceVarying(packFloats([
                0, uvBottom, 1, uvBottom, 1, uvTop,
                0, uvBottom, 1, uvTop, 0, uvTop,
            ]))
        } else if withUVs {
            uvs = .vertex(packFloats([
                0, uvBottom,
                1, uvBottom,
                1, uvTop,
                0, uvTop,
            ]))
        } else {
            uvs = nil
        }
        return try TriangleData(
            positions: packFloats(positions),
            indices: packUInt32(indices),
            colors: colors,
            normals: normals,
            uvs: uvs,
            opacity: opacity.map { v in packFloats([v, v, v, v]) },
            metallic: metallic.map { v in packFloats([v, v, v, v]) },
            roughness: roughness.map { v in packFloats([v, v, v, v]) },
            occlusion: occlusion.map { v in packFloats([v, v, v, v]) },
            emissive: emissive.map { e in packFloats((0..<4).flatMap { _ in [e.x, e.y, e.z] }) },
            materials: materials,
            textures: textures
        )
    }

    @MainActor
    private func renderPixels(
        renderer: GaussianRenderer,
        scene: [GaussianRenderer.Mesh],
        width: Int = 64,
        height: Int = 64,
        yaw: Float = 0,
        pitch: Float = 0,
        zoom: Float = 1,
        skybox: Bool = false,
        interactive: Bool = false,
        background: MTLClearColor = MTLClearColorMake(0, 0, 0, 1),
        framingBounds: (SIMD3<Float>, SIMD3<Float>)? = nil
    ) throws -> [UInt8] {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false
        )
        descriptor.storageMode = .shared
        descriptor.usage = [.renderTarget, .shaderRead]
        let target = try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor))
        let cmd = try renderer.frame(
            texture: target,
            yaw: yaw,
            pitch: pitch,
            zoom: zoom,
            skybox: skybox,
            interactive: interactive,
            scene: scene,
            background: background,
            framingBounds: framingBounds
        )
        cmd.commit()
        cmd.waitUntilCompleted()
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        target.getBytes(
            &bytes,
            bytesPerRow: width * 4,
            from: MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0
        )
        return bytes
    }

    private func pixelRGBA(_ bytes: [UInt8], width: Int, x: Int, y: Int) -> SIMD4<UInt8> {
        let o = (y * width + x) * 4
        // BGRA8Unorm -> (R, G, B, A)
        return SIMD4(bytes[o + 2], bytes[o + 1], bytes[o], bytes[o + 3])
    }

    private func luminance(_ p: SIMD4<UInt8>) -> Float {
        0.2126 * Float(p.x) + 0.7152 * Float(p.y) + 0.0722 * Float(p.z)
    }

    private func makeSingleTriangle(colors: [Float]? = nil, materials: [TriangleMaterial]? = nil,
                                    uvs: TriangleData.UVs? = nil, materialIDs: [UInt32]? = nil,
                                    textures: [Data] = []) throws -> TriangleData {
        try TriangleData(
            positions: packFloats([0, -1, -1, 0, 1, -1, 0, 0, 1]),
            indices: packUInt32([0, 1, 2]),
            colors: colors.map(packFloats),
            uvs: uvs,
            materialIDs: materialIDs.map(packUInt32),
            materials: materials,
            textures: textures
        )
    }

    // MARK: - Tests

    func testTriangleMaterialAndTextureValidation() throws {
        let rgbPNG = try makePNG(width: 2, height: 2, hasAlpha: false, pixels: [UInt8](repeating: 200, count: 12))
        let rgbaPNG = try makePNG(width: 2, height: 2, hasAlpha: true, pixels: [
            255, 0, 0, 128, 0, 255, 0, 255,
            0, 0, 255, 64, 255, 255, 255, 255,
        ])
        let grayPNG = try makeGrayscalePNG(width: 2, height: 2, value: 128)
        let uv = TriangleData.UVs.vertex(packFloats([0, 0, 1, 0, 0.5, 1]))

        // Empty materials rejected.
        XCTAssertThrowsError(try makeSingleTriangle(materials: []))
        // Multiple materials require materialIDs.
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(), TriangleMaterial()]))
        // Out-of-range materialID rejected.
        XCTAssertThrowsError(try makeSingleTriangle(
            materials: [TriangleMaterial(), TriangleMaterial()],
            materialIDs: [2]
        ))
        // Non-PNG, truncated PNG, and grayscale PNG rejected.
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial()], textures: [Data("not-a-png".utf8)]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial()], textures: [rgbPNG.prefix(16)]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial()], textures: [grayPNG]))
        // `.a` selector on RGB PNG (color type 2) rejected.
        XCTAssertThrowsError(try makeSingleTriangle(
            materials: [TriangleMaterial(opacityMap: .init(0, .a))],
            uvs: uv,
            textures: [rgbPNG]
        ))
        // Missing UVs or out-of-range texture index rejected.
        XCTAssertThrowsError(try makeSingleTriangle(
            materials: [TriangleMaterial(baseColorMap: 0)],
            uvs: nil,
            textures: [rgbPNG]
        ))
        XCTAssertThrowsError(try makeSingleTriangle(
            materials: [TriangleMaterial(baseColorMap: 1)],
            uvs: uv,
            textures: [rgbPNG]
        ))
        // Invalid cutoff, factors, normalScale, emissiveFactor, and PBR vertex colors rejected.
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(alphaMode: .mask(cutoff: 1.2))]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(alphaMode: .mask(cutoff: .nan))]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(opacityFactor: -0.1)]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(metallicFactor: 1.5)]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(roughnessFactor: .infinity)]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(occlusionStrength: -0.5)]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(normalScale: -1)]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(normalScale: .greatestFiniteMagnitude)]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(emissiveFactor: SIMD3(-1, 0, 0))]))
        XCTAssertThrowsError(try makeSingleTriangle(materials: [TriangleMaterial(baseColorFactor: SIMD3(1.1, 0, 0))]))
        XCTAssertThrowsError(try makeSingleTriangle(
            colors: [1.5, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1],
            materials: [TriangleMaterial()]
        ))

        // Valid RGBA PNG with `.a` selector succeeds.
        let valid = try makeSingleTriangle(
            colors: [0.5, 0.5, 0.5, 1, 0.5, 0.5, 0.5, 1, 0.5, 0.5, 0.5, 1],
            materials: [TriangleMaterial(alphaMode: .blend, baseColorMap: 0, opacityMap: .init(0, .a))],
            uvs: uv,
            textures: [rgbaPNG]
        )
        XCTAssertTrue(valid.isPBR)
        XCTAssertGreaterThan(valid.estimatedByteSize, rgbaPNG.count)
    }

    @MainActor
    func testLegacyMeshShadingUnchangedByPBRSupport() async throws {
        let renderer = try await GaussianRenderer.empty()
        let bounds = (SIMD3<Float>(-0.2, -1, -1), SIMD3<Float>(0.2, 1, 1))
        let legacyDefault = try makeQuad(x: 0, color: nil, withNormals: true)
        let legacyColored = try makeQuad(x: 0, color: SIMD4(0.5, 0.5, 0.5, 1), withNormals: true)
        let pbrColored = try makeQuad(x: 0, color: SIMD4(0.5, 0.5, 0.5, 1), metallic: 0, roughness: 1,
                                      materials: [TriangleMaterial()])
        XCTAssertFalse(legacyDefault.isPBR)
        XCTAssertFalse(legacyColored.isPBR)
        XCTAssertTrue(pbrColored.isPBR)

        let pDefault = pixelRGBA(try renderPixels(
            renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: legacyDefault, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds
        ), width: 64, x: 32, y: 32)
        // studioFragment formula for uncolored mesh: 0.78 * (0.65 + 0.45 * dot((1,0,0), normalize(0.7,-0.4,0.7)))
        let key = simd_normalize(SIMD3<Float>(0.7, -0.4, 0.7))
        let expectedGray = UInt8((0.78 * (0.65 + 0.45 * max(key.x, 0)) * 255).rounded())
        XCTAssertLessThanOrEqual(abs(Int(pDefault.x) - Int(expectedGray)), 2)
        XCTAssertEqual(pDefault.x, pDefault.y)
        XCTAssertEqual(pDefault.y, pDefault.z)
        XCTAssertEqual(pDefault.w, 255)

        let pLegacy = pixelRGBA(try renderPixels(
            renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: legacyColored, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds
        ), width: 64, x: 32, y: 32)
        let expectedColored = UInt8((0.5 * (0.65 + 0.45 * max(key.x, 0)) * 255).rounded())
        XCTAssertLessThanOrEqual(abs(Int(pLegacy.x) - Int(expectedColored)), 2)

        // PBR path treats vertex color 0.5 as sRGB (~0.214 linear) rather than linear 0.5,
        // producing a visibly distinct shading curve from the legacy un-converted path.
        let pPBR = pixelRGBA(try renderPixels(
            renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: pbrColored, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds
        ), width: 64, x: 32, y: 32)
        XCTAssertNotEqual(pLegacy.x, pPBR.x)
        XCTAssertLessThan(pPBR.x, pLegacy.x)
    }

    @MainActor
    func testVertexSRGBLinearMetallicRoughnessEmissionAndAO() async throws {
        let renderer = try await GaussianRenderer.empty()
        let bounds = (SIMD3<Float>(-0.2, -1, -1), SIMD3<Float>(0.2, 1, 1))
        let base = SIMD4<Float>(0.8, 0.4, 0.2, 1)

        // 1. Metallic vs dielectric response with identical colored albedo.
        let dielectric = try makeQuad(color: base, metallic: 0, roughness: 0.25, materials: [TriangleMaterial()])
        let metal = try makeQuad(color: base, metallic: 1, roughness: 0.25, materials: [TriangleMaterial()])
        let pDiel = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: dielectric, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds), width: 64, x: 32, y: 32)
        let pMetal = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: metal, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds), width: 64, x: 32, y: 32)
        XCTAssertNotEqual(pDiel, pMetal)
        // Conductor tint multiplies specular by albedo, so R remains strongly dominant over B.
        XCTAssertGreaterThan(Int(pMetal.x), Int(pMetal.z) + 25)

        // 2. Smooth vs rough GGX specular peak facing halfway between camera (+X) and studio key.
        let halfVec = simd_normalize(SIMD3<Float>(1, 0, 0) + simd_normalize(SIMD3<Float>(0.7, -0.4, 0.7)))
        let specQuadSmooth = try TriangleData(
            positions: packFloats([0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1]),
            indices: packUInt32([0, 1, 2, 0, 2, 3]),
            colors: packFloats((0..<4).flatMap { _ in [0.8, 0.8, 0.8, 1] }),
            normals: packFloats((0..<4).flatMap { _ in [halfVec.x, halfVec.y, halfVec.z] }),
            metallic: packFloats([1, 1, 1, 1]),
            roughness: packFloats([0.1, 0.1, 0.1, 0.1]),
            materials: [TriangleMaterial()]
        )
        let specQuadRough = try TriangleData(
            positions: specQuadSmooth.positions,
            indices: specQuadSmooth.indices,
            colors: specQuadSmooth.colors,
            normals: specQuadSmooth.normals,
            metallic: specQuadSmooth.metallic,
            roughness: packFloats([0.9, 0.9, 0.9, 0.9]),
            materials: [TriangleMaterial()]
        )
        let pSmooth = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: specQuadSmooth, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds), width: 64, x: 32, y: 32)
        let pRough = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: specQuadRough, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds), width: 64, x: 32, y: 32)
        XCTAssertGreaterThan(luminance(pSmooth), luminance(pRough) + 30)

        // 3. Linear emission on black base color emits strongly in red channel.
        let emissive = try makeQuad(
            color: SIMD4(0, 0, 0, 1),
            emissive: SIMD3(1.0, 0.0, 0.0),
            materials: [TriangleMaterial()]
        )
        let pEmit = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: emissive, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds), width: 64, x: 32, y: 32)
        XCTAssertGreaterThan(pEmit.x, 200)
        XCTAssertLessThan(pEmit.y, 60)

        // 4. AO modulated by occlusionStrength: strength 0 ignores AO=0, strength 1 darkens sharply.
        let aoIgnored = try makeQuad(
            color: SIMD4(0.8, 0.8, 0.8, 1),
            occlusion: 0,
            materials: [TriangleMaterial(occlusionStrength: 0)]
        )
        let aoFull = try makeQuad(
            color: SIMD4(0.8, 0.8, 0.8, 1),
            occlusion: 0,
            materials: [TriangleMaterial(occlusionStrength: 1)]
        )
        let pAO0 = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: aoIgnored, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds), width: 64, x: 32, y: 32)
        let pAO1 = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: aoFull, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds), width: 64, x: 32, y: 32)
        XCTAssertGreaterThan(luminance(pAO0), luminance(pAO1) + 40)
    }

    @MainActor
    func testAlphaModesOpaqueMaskBlendAndNoDoubleOpacity() async throws {
        let renderer = try await GaussianRenderer.empty()
        let bounds = (SIMD3<Float>(-0.2, -1, -1), SIMD3<Float>(0.2, 1, 1))
        let bg = MTLClearColorMake(0, 0, 1, 1)

        // `.opaque` ignores low opacity and outputs solid alpha = 255 over blue background.
        let opaqueLow = try makeQuad(
            color: SIMD4(1, 0, 0, 0.2),
            opacity: 0.2,
            materials: [TriangleMaterial(alphaMode: .opaque)]
        )
        let pOpaque = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: opaqueLow, minimum: bounds.0, maximum: bounds.1)],
            background: bg, framingBounds: bounds), width: 64, x: 32, y: 32)
        XCTAssertGreaterThan(pOpaque.x, 180)
        XCTAssertLessThan(pOpaque.z, 60)
        XCTAssertEqual(pOpaque.w, 255)

        // `.mask(cutoff: 0.5)` discards 0.3 (leaves blue background) and keeps 0.7 solid red.
        let maskDiscard = try makeQuad(
            color: SIMD4(1, 0, 0, 1),
            opacity: 0.3,
            materials: [TriangleMaterial(alphaMode: .mask(cutoff: 0.5))]
        )
        let maskKeep = try makeQuad(
            color: SIMD4(1, 0, 0, 1),
            opacity: 0.7,
            materials: [TriangleMaterial(alphaMode: .mask(cutoff: 0.5))]
        )
        let pDiscard = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: maskDiscard, minimum: bounds.0, maximum: bounds.1)],
            background: bg, framingBounds: bounds), width: 64, x: 32, y: 32)
        let pKeep = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: maskKeep, minimum: bounds.0, maximum: bounds.1)],
            background: bg, framingBounds: bounds), width: 64, x: 32, y: 32)
        XCTAssertEqual(pDiscard, SIMD4<UInt8>(0, 0, 255, 255))
        XCTAssertGreaterThan(pKeep.x, 180)
        XCTAssertLessThan(pKeep.z, 60)

        // No double opacity: colors.a = 0.5 AND vertex opacity = 0.5 must match vertex opacity = 0.5 alone
        // (effective alpha ~0.5, NOT 0.25).
        let singleAlpha = try makeQuad(
            color: SIMD4(1, 0, 0, 1),
            opacity: 0.5,
            emissive: SIMD3(1, 0, 0),
            materials: [TriangleMaterial(alphaMode: .blend, baseColorFactor: .zero)]
        )
        let bothAlpha = try makeQuad(
            color: SIMD4(1, 0, 0, 0.5),
            opacity: 0.5,
            emissive: SIMD3(1, 0, 0),
            materials: [TriangleMaterial(alphaMode: .blend, baseColorFactor: .zero)]
        )
        let pSingle = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: singleAlpha, minimum: bounds.0, maximum: bounds.1)],
            background: bg, framingBounds: bounds), width: 64, x: 32, y: 32)
        let pBoth = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: bothAlpha, minimum: bounds.0, maximum: bounds.1)],
            background: bg, framingBounds: bounds), width: 64, x: 32, y: 32)
        XCTAssertLessThanOrEqual(abs(Int(pSingle.x) - Int(pBoth.x)), 2)
        XCTAssertLessThanOrEqual(abs(Int(pSingle.z) - Int(pBoth.z)), 2)
        // At alpha=0.5 over blue=255, Khronos PBR Neutral maps emissive (1,0,0) to sRGB B~34,
        // so 0.5*34 + 0.5*255 ~= 145 (double opacity 0.25 would yield ~= 200).
        XCTAssertLessThanOrEqual(abs(Int(pBoth.z) - 145), 6)

        // Same no-double-opacity check with opacityMap = 0.5 overriding vertex opacity = 0.5 and colors.a = 0.5.
        let opPNG = try makePNG(width: 2, height: 2, hasAlpha: true, pixels: [
            255, 255, 255, 128, 255, 255, 255, 128,
            255, 255, 255, 128, 255, 255, 255, 128,
        ])
        let mappedAlpha = try makeQuad(
            color: SIMD4(1, 0, 0, 0.5),
            opacity: 0.5,
            emissive: SIMD3(1, 0, 0),
            withUVs: true,
            materials: [TriangleMaterial(alphaMode: .blend, baseColorFactor: .zero, opacityMap: .init(0, .a))],
            textures: [opPNG]
        )
        let pMapped = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: mappedAlpha, minimum: bounds.0, maximum: bounds.1)],
            background: bg, framingBounds: bounds), width: 64, x: 32, y: 32)
        XCTAssertLessThanOrEqual(abs(Int(pMapped.z) - 145), 6)
    }

    @MainActor
    func testBlendIntraMeshSolidOverlapAndTranslucentDepthOrdering() async throws {
        let renderer = try await GaussianRenderer.empty()
        let bounds = (SIMD3<Float>(-1, -1, -1), SIMD3<Float>(1, 1, 1))
        let bg = MTLClearColorMake(0, 0, 0, 1)

        // Helper packing two overlapping quads inside ONE `.blend` mesh in chosen triangle order.
        func twoQuadBlendMesh(
            nearColor: SIMD4<Float>,
            farColor: SIMD4<Float>,
            nearFirst: Bool
        ) throws -> TriangleData {
            // Near quad at x = +0.5, far quad at x = -0.5; camera sits on +X looking toward -X.
            let nearPos: [Float] = [0.5, -1, -1, 0.5, 1, -1, 0.5, 1, 1, 0.5, -1, 1]
            let farPos: [Float] = [-0.5, -1, -1, -0.5, 1, -1, -0.5, 1, 1, -0.5, -1, 1]
            let nearCol = (0..<4).flatMap { _ in [nearColor.x, nearColor.y, nearColor.z, nearColor.w] }
            let farCol = (0..<4).flatMap { _ in [farColor.x, farColor.y, farColor.z, farColor.w] }
            let positions = nearFirst ? (nearPos + farPos) : (farPos + nearPos)
            let colors = nearFirst ? (nearCol + farCol) : (farCol + nearCol)
            let indices: [UInt32] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]
            let normals: [Float] = (0..<8).flatMap { _ in [1, 0, 0] }
            return try TriangleData(
                positions: packFloats(positions),
                indices: packUInt32(indices),
                colors: packFloats(colors),
                normals: packFloats(normals),
                materials: [TriangleMaterial(alphaMode: .blend, roughnessFactor: 1)]
            )
        }

        // Exact reference for a single solid red quad under studio dielectric Fresnel (~B=32).
        let refRed = try makeQuad(x: 0.5, color: SIMD4(1, 0, 0, 1), materials: [TriangleMaterial(alphaMode: .opaque, roughnessFactor: 1)])
        let pRefRed = pixelRGBA(try renderPixels(
            renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: refRed, minimum: bounds.0, maximum: bounds.1)],
            background: bg,
            framingBounds: bounds
        ), width: 64, x: 32, y: 32)

        // 1. Solid red (a=1) in front of solid blue (a=1) inside ONE `.blend` mesh:
        // nearest solid region must win regardless of triangle submission order.
        for nearFirst in [true, false] {
            let solidOverlap = try twoQuadBlendMesh(
                nearColor: SIMD4(1, 0, 0, 1),
                farColor: SIMD4(0, 0, 1, 1),
                nearFirst: nearFirst
            )
            let p = pixelRGBA(try renderPixels(
                renderer: renderer,
                scene: [GaussianRenderer.Mesh(geometry: solidOverlap, minimum: bounds.0, maximum: bounds.1)],
                background: bg,
                framingBounds: bounds
            ), width: 64, x: 32, y: 32)
            XCTAssertGreaterThan(p.x, 150, "nearFirst=\(nearFirst): near red must win")
            XCTAssertLessThanOrEqual(abs(Int(p.x) - Int(pRefRed.x)), 1, "nearFirst=\(nearFirst): must match solid red")
            XCTAssertLessThanOrEqual(abs(Int(p.z) - Int(pRefRed.z)), 1, "nearFirst=\(nearFirst): far blue must not overwrite near red")
        }

        // 2. Solid red (a=1) in front of translucent blue (a=0.5) inside ONE mixed `.blend` mesh:
        // translucent back must be rejected by depth buffer written during solid pass.
        for nearFirst in [true, false] {
            let solidOverTrans = try twoQuadBlendMesh(
                nearColor: SIMD4(1, 0, 0, 1),
                farColor: SIMD4(0, 0, 1, 0.5),
                nearFirst: nearFirst
            )
            let p = pixelRGBA(try renderPixels(
                renderer: renderer,
                scene: [GaussianRenderer.Mesh(geometry: solidOverTrans, minimum: bounds.0, maximum: bounds.1)],
                background: bg,
                framingBounds: bounds
            ), width: 64, x: 32, y: 32)
            XCTAssertGreaterThan(p.x, 150, "nearFirst=\(nearFirst): solid red in front must remain solid")
            XCTAssertLessThanOrEqual(abs(Int(p.z) - Int(pRefRed.z)), 1, "nearFirst=\(nearFirst): translucent blue behind must be occluded")
        }

        // 3. Translucent green (a=0.5) in front of solid red (a=1) inside ONE mixed `.blend` mesh:
        // translucent front must composite over solid back in BOTH orders.
        for nearFirst in [true, false] {
            let transOverSolid = try twoQuadBlendMesh(
                nearColor: SIMD4(0, 1, 0, 0.5),
                farColor: SIMD4(1, 0, 0, 1),
                nearFirst: nearFirst
            )
            let p = pixelRGBA(try renderPixels(
                renderer: renderer,
                scene: [GaussianRenderer.Mesh(geometry: transOverSolid, minimum: bounds.0, maximum: bounds.1)],
                background: bg,
                framingBounds: bounds
            ), width: 64, x: 32, y: 32)
            XCTAssertGreaterThan(p.x, 60, "nearFirst=\(nearFirst): red behind must show through")
            XCTAssertGreaterThan(p.y, 60, "nearFirst=\(nearFirst): green in front must blend on top")
        }

        // 4. Solid `.blend` mesh in front of a Gaussian splat occludes the splat via depth buffer.
        let blueSplat = try GaussianCloud(
            xyz: [-0.5, 0, 0],
            scaling: [1.5, 1.5, 1.5],
            quaternion: [1, 0, 0, 0],
            opacity: [20],
            rgbSH: [-1.772, -1.772, 1.772], // bright blue after 0.5 + 0.282 * c
            shDegree: 0
        )
        let splatRenderer = try await GaussianRenderer.prepare(blueSplat)
        let frontSolidRed = try makeQuad(
            x: 0.5,
            color: SIMD4(1, 0, 0, 1),
            materials: [TriangleMaterial(alphaMode: .blend)]
        )
        let pOccluded = pixelRGBA(try renderPixels(
            renderer: splatRenderer,
            scene: [GaussianRenderer.Mesh(geometry: frontSolidRed, minimum: bounds.0, maximum: bounds.1)],
            background: bg,
            framingBounds: bounds
        ), width: 64, x: 32, y: 32)
        XCTAssertGreaterThan(pOccluded.x, 150)
        XCTAssertLessThanOrEqual(abs(Int(pOccluded.z) - Int(pRefRed.z)), 2)
    }

    @MainActor
    func testIndexedPNGMapsChannelSelectorsAndBottomLeftUVs() async throws {
        let renderer = try await GaussianRenderer.empty()
        let bounds = (SIMD3<Float>(-0.2, -1, -1), SIMD3<Float>(0.2, 1, 1))
        let bg = MTLClearColorMake(0, 0, 1, 1)

        // 1x16 sRGB PNG: top 8 rows (rows 0..<8, v > 0.5) are bright red, bottom 8 rows (rows 8..<16, v < 0.5) are bright green.
        var topBottomPixels: [UInt8] = []
        for _ in 0..<8 { topBottomPixels.append(contentsOf: [255, 0, 0]) }
        for _ in 0..<8 { topBottomPixels.append(contentsOf: [0, 255, 0]) }
        let topBottomPNG = try makePNG(width: 1, height: 16, hasAlpha: false, pixels: topBottomPixels)
        for faceVarying in [false, true] {
            let quad = try makeQuad(
                withUVs: !faceVarying,
                faceVaryingUVs: faceVarying,
                materials: [TriangleMaterial(
                    baseColorFactor: .zero,
                    emissiveFactor: SIMD3(0.7, 0.7, 0.7),
                    emissiveMap: 0
                )],
                textures: [topBottomPNG]
            )
            let pixels = try renderPixels(
                renderer: renderer,
                scene: [GaussianRenderer.Mesh(geometry: quad, minimum: bounds.0, maximum: bounds.1)],
                framingBounds: bounds
            )
            let top = pixelRGBA(pixels, width: 64, x: 32, y: 22)
            let bottom = pixelRGBA(pixels, width: 64, x: 32, y: 42)
            XCTAssertGreaterThan(top.x, 180, "faceVarying=\(faceVarying): v=1 top must sample red rows 0..<8")
            XCTAssertLessThan(top.y, 30)
            XCTAssertGreaterThan(bottom.y, 180, "faceVarying=\(faceVarying): v=0 bottom must sample green rows 8..<16")
            XCTAssertLessThan(bottom.x, 30)
        }
        // Direct baseColorMap check on the same red-top / green-bottom fixture.
        let baseQuad = try makeQuad(
            withUVs: true,
            materials: [TriangleMaterial(roughnessFactor: 1, baseColorMap: 0)],
            textures: [topBottomPNG]
        )
        let basePixels = try renderPixels(
            renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: baseQuad, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds
        )
        let baseTop = pixelRGBA(basePixels, width: 64, x: 32, y: 22)
        let baseBottom = pixelRGBA(basePixels, width: 64, x: 32, y: 42)
        XCTAssertGreaterThan(baseTop.x, 160)
        XCTAssertGreaterThan(Int(baseTop.x), Int(baseTop.y) + 100)
        XCTAssertGreaterThan(baseBottom.y, 160)
        XCTAssertGreaterThan(Int(baseBottom.y), Int(baseBottom.x) + 100)

        // Straight unpremultiplied RGBA PNG: RGB=(255, 0, 0) with low A=64 (~0.25).
        // If decoded premultiplied, red would be ~64 instead of 255 before alpha blend!
        let straightPNG = try makePNG(width: 2, height: 2, hasAlpha: true, pixels: [
            255, 0, 0, 64, 255, 0, 0, 64,
            255, 0, 0, 64, 255, 0, 0, 64,
        ])
        let straightQuad = try makeQuad(
            withUVs: true,
            materials: [TriangleMaterial(
                alphaMode: .blend,
                baseColorFactor: .zero,
                opacityMap: .init(0, .a),
                emissiveMap: 0
            )],
            textures: [straightPNG]
        )
        let pStraight = pixelRGBA(try renderPixels(
            renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: straightQuad, minimum: bounds.0, maximum: bounds.1)],
            background: bg,
            framingBounds: bounds
        ), width: 64, x: 32, y: 32)
        // Straight emissive red (~240 sRGB) * 0.251 ~= 60 (premultiplied decode would collapse to ~15).
        XCTAssertGreaterThan(pStraight.x, 45)

        // Packed ORM PNG (R=occlusion, G=roughness, B=metallic): verify channel selectors work independently.
        let ormHighAO = try makePNG(width: 2, height: 2, hasAlpha: false, pixels: [
            255, 255, 0, 255, 255, 0,
            255, 255, 0, 255, 255, 0,
        ])
        let ormLowAO = try makePNG(width: 2, height: 2, hasAlpha: false, pixels: [
            0, 255, 0, 0, 255, 0,
            0, 255, 0, 0, 255, 0,
        ])
        let qHighAO = try makeQuad(
            color: SIMD4(0.8, 0.8, 0.8, 1),
            withUVs: true,
            materials: [TriangleMaterial(
                metallicMap: .init(0, .b),
                roughnessMap: .init(0, .g),
                occlusionMap: .init(0, .r)
            )],
            textures: [ormHighAO]
        )
        let qLowAO = try makeQuad(
            color: SIMD4(0.8, 0.8, 0.8, 1),
            withUVs: true,
            materials: [TriangleMaterial(
                metallicMap: .init(0, .b),
                roughnessMap: .init(0, .g),
                occlusionMap: .init(0, .r)
            )],
            textures: [ormLowAO]
        )
        let pHighAO = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: qHighAO, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds), width: 64, x: 32, y: 32)
        let pLowAO = pixelRGBA(try renderPixels(renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: qLowAO, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds), width: 64, x: 32, y: 32)
        XCTAssertGreaterThan(luminance(pHighAO), luminance(pLowAO) + 40)
    }

    @MainActor
    func testTangentSpaceNormalMapping() async throws {
        let renderer = try await GaussianRenderer.empty()
        let bounds = (SIMD3<Float>(-0.2, -1, -1), SIMD3<Float>(0.2, 1, 1))
        func solidNormalPNG(_ r: UInt8, _ g: UInt8, _ b: UInt8) throws -> Data {
            try makePNG(width: 2, height: 2, hasAlpha: false, pixels: [
                r, g, b, r, g, b,
                r, g, b, r, g, b,
            ])
        }
        // Studio key = normalize(0.7, -0.4, 0.7). On our quad, +U = +Y (screen right) and +V = +Z (screen up).
        // Therefore -X normal map tilts toward key (-Y) -> brighter than +X; +Y normal map tilts toward key (+Z) -> brighter than -Y.
        let negX = try solidNormalPNG(32, 128, 220)
        let posX = try solidNormalPNG(224, 128, 220)
        let posY = try solidNormalPNG(128, 224, 220)
        let negY = try solidNormalPNG(128, 32, 220)

        func renderNormal(_ png: Data, scale: Float = 1) throws -> SIMD4<UInt8> {
            let quad = try makeQuad(
                color: SIMD4(0.8, 0.8, 0.8, 1),
                withUVs: true,
                materials: [TriangleMaterial(roughnessFactor: 0.9, normalScale: scale, normalMap: 0)],
                textures: [png]
            )
            return pixelRGBA(try renderPixels(
                renderer: renderer,
                scene: [GaussianRenderer.Mesh(geometry: quad, minimum: bounds.0, maximum: bounds.1)],
                framingBounds: bounds
            ), width: 64, x: 32, y: 32)
        }

        let pNegX = try renderNormal(negX)
        let pPosX = try renderNormal(posX)
        let pPosY = try renderNormal(posY)
        let pNegY = try renderNormal(negY)
        let pFlatNegX = try renderNormal(negX, scale: 0)
        let pFlatPosX = try renderNormal(posX, scale: 0)

        XCTAssertGreaterThan(luminance(pNegX), luminance(pPosX) + 15)
        XCTAssertGreaterThan(luminance(pPosY), luminance(pNegY) + 15)
        XCTAssertLessThanOrEqual(abs(Int(pFlatNegX.x) - Int(pFlatPosX.x)), 1)
    }

    @MainActor
    func testMultiMaterialFaceSubsetsAndLODCaptureIntegration() async throws {
        let renderer = try await GaussianRenderer.empty()
        let redPNG = try makePNG(width: 2, height: 2, hasAlpha: false, pixels: [
            255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0,
        ])
        let greenPNG = try makePNG(width: 2, height: 2, hasAlpha: false, pixels: [
            0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0,
        ])

        // 4-triangle mesh with interleaved material IDs [1, 0, 1, 0] and face-varying UVs.
        // Left half (y < 0): material 0 (emissive red). Right half (y > 0): material 1 (emissive green).
        let positions: [Float] = [
            0, -1, -1,  0, 0, -1,  0, 0, 1,  0, -1, 1, // left quad (0..3)
            0,  0, -1,  0, 1, -1,  0, 1, 1,  0,  0, 1, // right quad (4..7)
        ]
        // Interleave material 1, 0, 1, 0 to force submesh reordering + lockstep faceVarying UV reordering.
        let indices: [UInt32] = [
            4, 5, 6, // tri 0 -> mat 1
            0, 1, 2, // tri 1 -> mat 0
            4, 6, 7, // tri 2 -> mat 1
            0, 2, 3, // tri 3 -> mat 0
        ]
        let fuv: [Float] = [
            0, 0, 1, 0, 1, 1,
            0, 0, 1, 0, 1, 1,
            0, 0, 1, 1, 0, 1,
            0, 0, 1, 1, 0, 1,
        ]
        let matIDs: [UInt32] = [1, 0, 1, 0]
        let mat0 = TriangleMaterial(baseColorFactor: .zero, emissiveMap: 0)
        let mat1 = TriangleMaterial(baseColorFactor: .zero, emissiveMap: 1)
        let multi = try TriangleData(
            positions: packFloats(positions),
            indices: packUInt32(indices),
            normals: packFloats((0..<8).flatMap { _ in [1, 0, 0] }),
            uvs: .faceVarying(packFloats(fuv)),
            materialIDs: packUInt32(matIDs),
            materials: [mat0, mat1],
            textures: [redPNG, greenPNG]
        )
        let bounds = (SIMD3<Float>(-0.2, -1, -1), SIMD3<Float>(0.2, 1, 1))
        let pixels = try renderPixels(
            renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: multi, minimum: bounds.0, maximum: bounds.1)],
            framingBounds: bounds
        )
        let left = pixelRGBA(pixels, width: 64, x: 16, y: 32)
        let right = pixelRGBA(pixels, width: 64, x: 48, y: 32)
        XCTAssertGreaterThan(left.x, 200)
        XCTAssertLessThan(left.y, 60)
        XCTAssertGreaterThan(right.y, 200)
        XCTAssertLessThan(right.x, 60)

        // Build a denser textured PBR grid, verify MeshSimplifier preserves materials/textures/isPBR,
        // GPU textures are excluded from cachedMeshLODBytes, and interactive=false renders full L0.
        let nx = 10, ny = 10
        var gPos: [Float] = []
        var gNorm: [Float] = []
        var gUV: [Float] = []
        for iy in 0...ny {
            let v = Float(iy) / Float(ny)
            for ix in 0...nx {
                let u = Float(ix) / Float(nx)
                gPos.append(contentsOf: [0.05 * sin(u * .pi), u * 2 - 1, v * 2 - 1])
                gNorm.append(contentsOf: [1, 0, 0])
                gUV.append(contentsOf: [u, v])
            }
        }
        var gIdx: [UInt32] = []
        var gMats: [UInt32] = []
        for iy in 0..<ny {
            for ix in 0..<nx {
                let a = UInt32(iy * (nx + 1) + ix)
                let b = a + 1
                let c = a + UInt32(nx + 1)
                let d = c + 1
                gIdx.append(contentsOf: [a, b, d, a, d, c])
                let m: UInt32 = ix >= nx / 2 ? 1 : 0
                gMats.append(contentsOf: [m, m])
            }
        }
        let bigTex = try makePNG(
            width: 32,
            height: 32,
            hasAlpha: false,
            pixels: (0..<(32 * 32)).flatMap { _ in [UInt8(255), 0, 0] }
        )
        let pbrGrid = try TriangleData(
            positions: packFloats(gPos),
            indices: packUInt32(gIdx),
            normals: packFloats(gNorm),
            uvs: .vertex(packFloats(gUV)),
            materialIDs: packUInt32(gMats),
            materials: [mat0, mat1],
            textures: [bigTex, greenPNG]
        )
        var policy = MeshLODPolicy.default
        policy.targetTriangleCounts = [60]
        policy.minimumTrianglesForLOD = 16
        let chain = try await MeshSimplifier.buildLODChain(for: pbrGrid, policy: policy)
        XCTAssertFalse(chain.levels.isEmpty)
        let simplified = chain.levels[0].data
        XCTAssertTrue(simplified.isPBR)
        XCTAssertEqual(simplified.materials, pbrGrid.materials)
        XCTAssertEqual(simplified.textures, pbrGrid.textures)

        renderer.lodPolicy = policy
        try renderer.setLODChain(chain, for: pbrGrid)
        // cachedMeshLODBytes tracks simplified GPU geometry buffers only, not shared textures.
        let expectedLODBytes = renderer.cachedMeshLODBytes
        XCTAssertGreaterThan(expectedLODBytes, 0)
        // Capture frame (`interactive: false`) renders full L0 and keeps PBR shading intact.
        let capturePixels = try renderPixels(
            renderer: renderer,
            scene: [GaussianRenderer.Mesh(geometry: pbrGrid, minimum: bounds.0, maximum: bounds.1)],
            interactive: false,
            framingBounds: bounds
        )
        let capLeft = pixelRGBA(capturePixels, width: 64, x: 16, y: 32)
        let capRight = pixelRGBA(capturePixels, width: 64, x: 48, y: 32)
        XCTAssertGreaterThan(capLeft.x, 200)
        XCTAssertGreaterThan(capRight.y, 200)
        XCTAssertEqual(renderer.cachedMeshLODBytes, expectedLODBytes)
    }
}
