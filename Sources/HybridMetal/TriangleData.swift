import Foundation
import ImageIO

/// Immutable, tightly packed triangle mesh buffers ready for Metal upload and
/// off-main-actor simplification.
///
/// All buffers use native little-endian layout with no `SIMD3` stride padding:
/// - `positions`: packed `Float32` XYZ triples (`12` bytes per vertex), finite.
/// - `indices`: packed `UInt32` triangle indices (`12` bytes per triangle);
///   every index must be strictly less than the vertex count.
/// - `colors`: optional packed `Float32` RGBA vertex colors (`16` bytes per
///   vertex), finite. When paired with `MLX3DRuntime.MeshPBR`, RGB holds sRGB
///   base color and A holds linear opacity (or use ``opacity`` independently
///   when RGB is absent). When `nil`, triangles shade with a neutral gray base
///   color.
/// - `opacity`: optional linear `Float32` per-vertex opacity (`4` bytes per
///   vertex), finite and in `0...1`. Kept independent of ``colors`` so either
///   channel can be present or omitted without synthesizing the other.
/// - `normals`: optional packed `Float32` unit XYZ vertex normals (`12` bytes
///   per vertex), finite with every component in `-1...1` and
///   `|‖n‖² - 1| < 1e-2` (matching `MLX3DRuntime.MeshPBR.validatePBR()`).
/// - `uvs`: optional bottom-left `Float32` UV pairs stored per vertex
///   (`8` bytes per vertex) or per triangle corner (`24` bytes per triangle).
/// - `materialIDs`: optional packed `UInt32` per-triangle material index
///   (`4` bytes per triangle), each `<= Int32.max` to match
///   `MLX3DRuntime.MeshPBR.faceMaterials`.
/// - `metallic`, `roughness`, `occlusion`: optional linear `Float32` scalar
///   channels (`4` bytes per vertex), finite and in `0...1`.
/// - `emissive`: optional linear `Float32` RGB vertex emission (`12` bytes per
///   vertex), finite and non-negative.
/// - `materials`: optional array of ``TriangleMaterial`` descriptors enabling
///   metallic-roughness PBR shading. When `materials` has more than one entry,
///   ``materialIDs`` is required and every ID must index `materials`.
/// - `textures`: optional array of encoded RGB or RGBA PNG payloads shared by
///   index across ``materials``. Base color and emission maps are sRGB;
///   metallic, roughness, opacity, occlusion, and normal maps are linear.
///
/// Legacy meshes with ``isPBR`` equal to `false` continue to render through the
/// unchanged `studioVertex` / `studioFragment` path.
///
/// Omitted (`nil`) channels remain `nil` through simplification and LOD
/// generation; no missing attribute is ever synthesized.
///
/// `TriangleData` conforms to both `Sendable` and ``TriangleGeometry`` so it
/// can be built off the main actor and passed directly to
/// ``GaussianRenderer/Mesh``.
public final class TriangleData: Sendable, TriangleGeometry {
    /// Storage layout for bottom-left `Float32` texture coordinates, matching
    /// `MLX3DRuntime.MeshPBR.UVs`.
    public enum UVs: Equatable, Sendable {
        /// Packed `(u, v)` pairs indexed by vertex (`8` bytes per vertex).
        case vertex(Data)
        /// Packed `(u, v)` pairs indexed by triangle corner in index order
        /// (`24` bytes per triangle).
        case faceVarying(Data)

        /// Byte count of the underlying UV buffer.
        public var byteCount: Int {
            switch self {
            case .vertex(let data), .faceVarying(let data): data.count
            }
        }
    }

    /// Packed `Float32` XYZ vertex coordinates (`12` bytes per vertex).
    public let positions: Data
    /// Packed `UInt32` triangle indices (`12` bytes per triangle).
    public let indices: Data
    /// Optional packed `Float32` RGBA vertex colors (`16` bytes per vertex).
    /// When paired with `MLX3DRuntime.MeshPBR`, RGB is sRGB and A is linear.
    public let colors: Data?
    /// Optional linear `Float32` per-vertex opacity in `0...1`, independent of ``colors``.
    public let opacity: Data?
    /// Optional packed `Float32` unit XYZ vertex normals (`12` bytes per vertex).
    public let normals: Data?
    /// Optional bottom-left `Float32` texture coordinates.
    public let uvs: UVs?
    /// Optional packed `UInt32` per-triangle material indices (`4` bytes per triangle).
    public let materialIDs: Data?
    /// Optional linear `Float32` per-vertex metallic values in `0...1`.
    public let metallic: Data?
    /// Optional linear `Float32` per-vertex roughness values in `0...1`.
    public let roughness: Data?
    /// Optional linear `Float32` per-vertex ambient occlusion values in `0...1`.
    public let occlusion: Data?
    /// Optional linear `Float32` per-vertex RGB emission (`>= 0`).
    public let emissive: Data?
    /// Optional PBR material descriptors enabling `pbrVertex` / `pbrFragment`.
    public let materials: [TriangleMaterial]?
    /// Encoded RGB or RGBA PNG texture payloads referenced by ``materials``.
    public let textures: [Data]

    /// Whether this mesh carries PBR materials, textures, or scalar/emission
    /// PBR channels and should be shaded with the metallic-roughness PBR path.
    /// Legacy meshes returning `false` use `studioVertex` / `studioFragment`.
    public var isPBR: Bool {
        materials != nil || !textures.isEmpty || opacity != nil || metallic != nil
            || roughness != nil || occlusion != nil || emissive != nil
    }

    /// Number of vertices stored in ``positions``.
    public var vertexCount: Int { positions.count / 12 }
    /// Number of triangles stored in ``indices``.
    public var triangleCount: Int { indices.count / 12 }
    /// Total byte size across all present vertex, index, attribute, and texture buffers.
    public var estimatedByteSize: Int {
        positions.count
            + indices.count
            + (colors?.count ?? 0)
            + (opacity?.count ?? 0)
            + (normals?.count ?? 0)
            + (uvs?.byteCount ?? 0)
            + (materialIDs?.count ?? 0)
            + (metallic?.count ?? 0)
            + (roughness?.count ?? 0)
            + (occlusion?.count ?? 0)
            + (emissive?.count ?? 0)
            + textures.reduce(0) { $0 + $1.count }
    }

    /// Creates validated packed triangle buffers.
    ///
    /// - Parameters:
    ///   - positions: Packed finite `Float32` XYZ vertex coordinates. Must be
    ///     non-empty and a multiple of `12` bytes.
    ///   - indices: Packed `UInt32` triangle indices. Must be non-empty, a
    ///     multiple of `12` bytes, and contain only indices below
    ///     `positions.count / 12`.
    ///   - colors: Optional packed finite `Float32` RGBA vertex colors
    ///     (`vertexCount * 16` bytes; sRGB RGB + linear alpha when paired with
    ///     `MLX3DRuntime.MeshPBR`).
    ///   - normals: Optional packed finite unit `Float32` XYZ vertex normals
    ///     (`vertexCount * 12` bytes, components in `-1...1`, strict
    ///     `|‖n‖² - 1| < 1e-2`).
    ///   - uvs: Optional finite bottom-left `Float32` UVs (`vertexCount * 8`
    ///     bytes for `.vertex` or `triangleCount * 24` bytes for
    ///     `.faceVarying`).
    ///   - materialIDs: Optional packed `UInt32` material index per triangle
    ///     (`triangleCount * 4` bytes, each `<= Int32.max`).
    ///   - opacity: Optional independent linear `Float32` per-vertex opacity
    ///     in `0...1` (`vertexCount * 4` bytes).
    ///   - metallic: Optional linear `Float32` per-vertex metallic values in
    ///     `0...1` (`vertexCount * 4` bytes).
    ///   - roughness: Optional linear `Float32` per-vertex roughness values in
    ///     `0...1` (`vertexCount * 4` bytes).
    ///   - occlusion: Optional linear `Float32` per-vertex ambient occlusion
    ///     values in `0...1` (`vertexCount * 4` bytes).
    ///   - emissive: Optional linear `Float32` per-vertex RGB emission `>= 0`
    ///     (`vertexCount * 12` bytes).
    ///   - materials: Optional non-empty array of ``TriangleMaterial``
    ///     descriptors. Pass `[TriangleMaterial()]` even for default PBR
    ///     settings with no maps or scalar channels so ``isPBR`` is `true` and
    ///     vertex RGB is treated as sRGB.
    ///   - textures: Optional encoded RGB or RGBA PNG payloads referenced by
    ///     ``materials``.
    /// - Throws: ``GaussianRenderer/Failure`` if any byte length is empty,
    ///   misaligned, mismatched, contains non-finite or out-of-range values,
    ///   contains an out-of-bounds vertex or material index, or fails PBR PNG
    ///   and material validation matching `MLX3DRuntime.Mesh.validatePBR()`.
    public init(
        positions: Data,
        indices: Data,
        colors: Data? = nil,
        normals: Data? = nil,
        uvs: UVs? = nil,
        materialIDs: Data? = nil,
        opacity: Data? = nil,
        metallic: Data? = nil,
        roughness: Data? = nil,
        occlusion: Data? = nil,
        emissive: Data? = nil,
        materials: [TriangleMaterial]? = nil,
        textures: [Data] = []
    ) throws {
        let count = positions.count / 12
        let triangles = indices.count / 12
        guard count > 0, count <= Int(UInt32.max), positions.count.isMultiple(of: 12),
              triangles > 0, indices.count.isMultiple(of: 12) else {
            throw GaussianRenderer.Failure("Invalid triangle attributes or index.")
        }
        guard Self.allFloatsFinite(positions, expectedBytes: count * 12) else {
            throw GaussianRenderer.Failure("Invalid triangle positions: expected finite Float32 XYZ triples.")
        }
        let validIndices = indices.withUnsafeBytes { bytes in
            stride(from: 0, to: bytes.count, by: 4).allSatisfy {
                bytes.loadUnaligned(fromByteOffset: $0, as: UInt32.self) < UInt32(count)
            }
        }
        guard validIndices else {
            throw GaussianRenderer.Failure("Invalid triangle attributes or index.")
        }
        if let colors, !Self.allFloatsFinite(colors, expectedBytes: count * 16) {
            throw GaussianRenderer.Failure("Invalid triangle colors: expected finite Float32 RGBA values.")
        }
        if let normals {
            guard Self.allUnitNormals(normals, expectedBytes: count * 12) else {
                throw GaussianRenderer.Failure("Invalid triangle normals: expected finite unit Float32 XYZ vectors.")
            }
        }
        if let uvs {
            switch uvs {
            case .vertex(let data):
                guard Self.allFloatsFinite(data, expectedBytes: count * 8) else {
                    throw GaussianRenderer.Failure("Invalid vertex UVs: expected finite Float32 pairs.")
                }
            case .faceVarying(let data):
                guard Self.allFloatsFinite(data, expectedBytes: triangles * 24) else {
                    throw GaussianRenderer.Failure("Invalid face-varying UVs: expected finite Float32 corner pairs.")
                }
            }
        }
        if let materialIDs {
            guard materialIDs.count == triangles * 4,
                  materialIDs.withUnsafeBytes({ bytes in
                      stride(from: 0, to: bytes.count, by: 4).allSatisfy {
                          bytes.loadUnaligned(fromByteOffset: $0, as: UInt32.self) <= UInt32(Int32.max)
                      }
                  }) else {
                throw GaussianRenderer.Failure("Invalid triangle materialIDs: expected non-negative Int32-compatible UInt32 per triangle.")
            }
        }
        if let opacity, !Self.allFloatsInRange(opacity, expectedBytes: count * 4, min: 0, max: 1) {
            throw GaussianRenderer.Failure("Invalid triangle opacity channel: expected finite values in 0...1.")
        }
        if let metallic, !Self.allFloatsInRange(metallic, expectedBytes: count * 4, min: 0, max: 1) {
            throw GaussianRenderer.Failure("Invalid triangle metallic channel: expected finite values in 0...1.")
        }
        if let roughness, !Self.allFloatsInRange(roughness, expectedBytes: count * 4, min: 0, max: 1) {
            throw GaussianRenderer.Failure("Invalid triangle roughness channel: expected finite values in 0...1.")
        }
        if let occlusion, !Self.allFloatsInRange(occlusion, expectedBytes: count * 4, min: 0, max: 1) {
            throw GaussianRenderer.Failure("Invalid triangle occlusion channel: expected finite values in 0...1.")
        }
        if let emissive, !Self.allFloatsInRange(emissive, expectedBytes: count * 12, min: 0, max: .greatestFiniteMagnitude) {
            throw GaussianRenderer.Failure("Invalid triangle emissive channel: expected finite non-negative Float32 RGB triples.")
        }
        let pbr = materials != nil || !textures.isEmpty || opacity != nil || metallic != nil
            || roughness != nil || occlusion != nil || emissive != nil
        if pbr, let colors, !Self.allFloatsInRange(colors, expectedBytes: count * 16, min: 0, max: 1) {
            throw GaussianRenderer.Failure("Invalid PBR triangle colors: expected finite Float32 RGBA values in 0...1.")
        }
        if let materials {
            guard !materials.isEmpty else {
                throw GaussianRenderer.Failure("Invalid PBR materials: array must not be empty.")
            }
            if let materialIDs {
                let validMaterialIDs = materialIDs.withUnsafeBytes { bytes in
                    stride(from: 0, to: bytes.count, by: 4).allSatisfy {
                        Int(bytes.loadUnaligned(fromByteOffset: $0, as: UInt32.self)) < materials.count
                    }
                }
                guard validMaterialIDs else {
                    throw GaussianRenderer.Failure("Invalid PBR materialIDs: index out of range for materials.")
                }
            } else if materials.count != 1 {
                throw GaussianRenderer.Failure("Invalid PBR materials: materialIDs is required when materials.count > 1.")
            }
        }
        var hasAlpha: [Bool] = []
        hasAlpha.reserveCapacity(textures.count)
        let pngSignature: [UInt8] = [137, 80, 78, 71, 13, 10, 26, 10]
        for data in textures {
            guard data.count > 25,
                  data.prefix(8).elementsEqual(pngSignature),
                  let source = CGImageSourceCreateWithData(data as CFData, nil),
                  CGImageSourceGetStatus(source) == .statusComplete,
                  CGImageSourceGetCount(source) == 1,
                  CGImageSourceCreateImageAtIndex(source, 0, nil) != nil else {
                throw GaussianRenderer.Failure("Invalid PBR PNG texture.")
            }
            let colorType = data[data.startIndex + 25]
            guard colorType == 2 || colorType == 6 else {
                throw GaussianRenderer.Failure("Invalid PBR PNG texture: expected RGB (color type 2) or RGBA (color type 6).")
            }
            hasAlpha.append(colorType == 6)
        }
        if let materials {
            for material in materials {
                if case .mask(let cutoff) = material.alphaMode, !(cutoff.isFinite && (0...1).contains(cutoff)) {
                    throw GaussianRenderer.Failure("Invalid PBR alpha cutoff: expected finite value in 0...1.")
                }
                for factor in [material.opacityFactor, material.metallicFactor, material.roughnessFactor, material.occlusionStrength].compactMap({ $0 }) {
                    guard factor.isFinite, (0...1).contains(factor) else {
                        throw GaussianRenderer.Failure("Invalid PBR scalar factor: expected finite value in 0...1.")
                    }
                }
                guard material.normalScale.isFinite, material.normalScale >= 0, (2 * material.normalScale).isFinite else {
                    throw GaussianRenderer.Failure("Invalid PBR normalScale: expected finite non-negative value with finite 2 * normalScale.")
                }
                for i in 0..<3 {
                    let base = material.baseColorFactor?[i] ?? 1
                    let emit = material.emissiveFactor?[i] ?? 1
                    guard base.isFinite, (0...1).contains(base), emit.isFinite, emit >= 0 else {
                        throw GaussianRenderer.Failure("Invalid PBR color factor.")
                    }
                }
                let channelMaps = [material.metallicMap, material.roughnessMap, material.opacityMap, material.occlusionMap].compactMap { $0 }
                let textureIndices = [material.baseColorMap, material.normalMap, material.emissiveMap].compactMap { $0 }
                    + channelMaps.map(\.texture)
                for index in textureIndices {
                    guard uvs != nil, hasAlpha.indices.contains(index) else {
                        throw GaussianRenderer.Failure("Invalid PBR texture reference: requires UVs and valid texture index.")
                    }
                }
                for map in channelMaps where map.component == .a && !hasAlpha[map.texture] {
                    throw GaussianRenderer.Failure("Invalid PBR channel selector: .a requires an RGBA PNG texture.")
                }
            }
        }
        self.positions = positions
        self.indices = indices
        self.colors = colors
        self.opacity = opacity
        self.normals = normals
        self.uvs = uvs
        self.materialIDs = materialIDs
        self.metallic = metallic
        self.roughness = roughness
        self.occlusion = occlusion
        self.emissive = emissive
        self.materials = materials
        self.textures = textures
    }

    /// Returns `self`, satisfying ``TriangleGeometry`` without copying.
    public func triangleData() -> TriangleData { self }

    private static func allFloatsFinite(_ data: Data, expectedBytes: Int) -> Bool {
        guard data.count == expectedBytes else { return false }
        return data.withUnsafeBytes { bytes in
            stride(from: 0, to: bytes.count, by: 4).allSatisfy {
                bytes.loadUnaligned(fromByteOffset: $0, as: Float.self).isFinite
            }
        }
    }

    private static func allFloatsInRange(_ data: Data, expectedBytes: Int, min lo: Float, max hi: Float) -> Bool {
        guard data.count == expectedBytes else { return false }
        return data.withUnsafeBytes { bytes in
            stride(from: 0, to: bytes.count, by: 4).allSatisfy {
                let value = bytes.loadUnaligned(fromByteOffset: $0, as: Float.self)
                return value.isFinite && value >= lo && value <= hi
            }
        }
    }

    private static func allUnitNormals(_ data: Data, expectedBytes: Int) -> Bool {
        guard data.count == expectedBytes else { return false }
        return data.withUnsafeBytes { bytes in
            stride(from: 0, to: bytes.count, by: 12).allSatisfy { offset in
                let nx = bytes.loadUnaligned(fromByteOffset: offset, as: Float.self)
                let ny = bytes.loadUnaligned(fromByteOffset: offset + 4, as: Float.self)
                let nz = bytes.loadUnaligned(fromByteOffset: offset + 8, as: Float.self)
                guard nx.isFinite, ny.isFinite, nz.isFinite,
                      nx >= -1, nx <= 1, ny >= -1, ny <= 1, nz >= -1, nz <= 1 else { return false }
                let lenSq = nx * nx + ny * ny + nz * nz
                return lenSq.isFinite && abs(lenSq - 1) < 1e-2
            }
        }
    }
}
