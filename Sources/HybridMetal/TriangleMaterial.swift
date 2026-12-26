import Foundation
import simd

/// Metallic-roughness PBR material descriptor matching
/// `MLX3DRuntime.PBRMaterial` semantics without introducing an external
/// package dependency.
///
/// Linear factors multiply their assigned texture map, or the corresponding
/// per-vertex channel when no map is assigned. A factor alone acts as a
/// constant; omitted (`nil`) inputs remain unauthored and fall back to the
/// shader defaults (white base color, opacity `1`, dielectric metallic `0`,
/// roughness `1`, zero emission, and neutral occlusion `1`).
///
/// Texture indices reference encoded RGB or RGBA PNG payloads stored in
/// ``TriangleData/textures``. Base color and emission maps are sampled as
/// sRGB and decoded to linear; metallic, roughness, opacity, occlusion, and
/// normal maps are sampled as linear data. Because base-color RGB and opacity
/// are tracked independently, select a base PNG's alpha channel explicitly via
/// ``opacityMap`` when needed.
public struct TriangleMaterial: Equatable, Sendable {
    /// Alpha compositing mode applied after resolving final linear opacity.
    public enum AlphaMode: Equatable, Sendable {
        /// Forces final alpha to `1.0` and writes depth during the opaque pass.
        case opaque
        /// Discards fragments whose resolved alpha is strictly below `cutoff`
        /// (`0...1`); surviving fragments write depth during the opaque pass.
        case mask(cutoff: Float)
        /// Outputs premultiplied linear-shaded color in a separate depth-read
        /// pass sorted back-to-front per instance after Gaussian splats.
        case blend
    }

    /// Selects a single linear channel from an encoded PNG texture in
    /// ``TriangleData/textures``. Packed ORM textures use `.r` for occlusion,
    /// `.g` for roughness, and `.b` for metallic.
    public struct Channel: Equatable, Sendable {
        /// RGBA component index passed to the fragment shader.
        public enum Component: UInt32, Equatable, Sendable {
            case r = 0
            case g = 1
            case b = 2
            case a = 3
        }

        /// Zero-based texture index into ``TriangleData/textures``.
        public var texture: Int
        /// Linear channel component to sample from ``texture``.
        public var component: Component

        /// Creates a channel selector.
        ///
        /// - Parameters:
        ///   - texture: Zero-based index into ``TriangleData/textures``.
        ///   - component: Channel component to read. Defaults to `.r`.
        public init(_ texture: Int, _ component: Component = .r) {
            self.texture = texture
            self.component = component
        }
    }

    /// Alpha handling mode for this material.
    public var alphaMode: AlphaMode
    /// Optional linear RGB base-color multiplier in `0...1`.
    public var baseColorFactor: SIMD3<Float>?
    /// Optional linear opacity multiplier in `0...1`.
    public var opacityFactor: Float?
    /// Optional linear metallic multiplier in `0...1`.
    public var metallicFactor: Float?
    /// Optional linear roughness multiplier in `0...1`.
    public var roughnessFactor: Float?
    /// Optional non-negative finite linear RGB emission multiplier.
    public var emissiveFactor: SIMD3<Float>?
    /// Ambient occlusion blend factor in `0...1` (`mix(1, rawAO, occlusionStrength)`).
    public var occlusionStrength: Float
    /// Tangent-space normal-map XY scale factor (`>= 0`, `2 * normalScale` finite).
    public var normalScale: Float
    /// Optional sRGB RGB base-color texture index in ``TriangleData/textures``.
    public var baseColorMap: Int?
    /// Optional linear metallic channel selector.
    public var metallicMap: Channel?
    /// Optional linear roughness channel selector.
    public var roughnessMap: Channel?
    /// Optional linear opacity channel selector (takes precedence over vertex opacity and vertex color alpha).
    public var opacityMap: Channel?
    /// Optional linear tangent-space normal-map texture index in ``TriangleData/textures``.
    public var normalMap: Int?
    /// Optional linear ambient-occlusion channel selector.
    public var occlusionMap: Channel?
    /// Optional sRGB RGB emissive texture index in ``TriangleData/textures``.
    public var emissiveMap: Int?

    /// Creates a PBR material descriptor.
    ///
    /// - Parameters:
    ///   - alphaMode: Alpha handling mode. Defaults to `.opaque`.
    ///   - baseColorFactor: Optional linear RGB multiplier in `0...1`.
    ///   - opacityFactor: Optional linear opacity multiplier in `0...1`.
    ///   - metallicFactor: Optional linear metallic multiplier in `0...1`.
    ///   - roughnessFactor: Optional linear roughness multiplier in `0...1`.
    ///   - emissiveFactor: Optional non-negative finite linear RGB emission multiplier.
    ///   - occlusionStrength: AO blend weight in `0...1`. Defaults to `1`.
    ///   - normalScale: Tangent-space normal XY multiplier. Defaults to `1`.
    ///   - baseColorMap: Optional sRGB base-color PNG index.
    ///   - metallicMap: Optional linear metallic channel selector.
    ///   - roughnessMap: Optional linear roughness channel selector.
    ///   - opacityMap: Optional linear opacity channel selector.
    ///   - normalMap: Optional linear tangent-space normal-map PNG index.
    ///   - occlusionMap: Optional linear ambient-occlusion channel selector.
    ///   - emissiveMap: Optional sRGB emissive PNG index.
    public init(
        alphaMode: AlphaMode = .opaque,
        baseColorFactor: SIMD3<Float>? = nil,
        opacityFactor: Float? = nil,
        metallicFactor: Float? = nil,
        roughnessFactor: Float? = nil,
        emissiveFactor: SIMD3<Float>? = nil,
        occlusionStrength: Float = 1,
        normalScale: Float = 1,
        baseColorMap: Int? = nil,
        metallicMap: Channel? = nil,
        roughnessMap: Channel? = nil,
        opacityMap: Channel? = nil,
        normalMap: Int? = nil,
        occlusionMap: Channel? = nil,
        emissiveMap: Int? = nil
    ) {
        self.alphaMode = alphaMode
        self.baseColorFactor = baseColorFactor
        self.opacityFactor = opacityFactor
        self.metallicFactor = metallicFactor
        self.roughnessFactor = roughnessFactor
        self.emissiveFactor = emissiveFactor
        self.occlusionStrength = occlusionStrength
        self.normalScale = normalScale
        self.baseColorMap = baseColorMap
        self.metallicMap = metallicMap
        self.roughnessMap = roughnessMap
        self.opacityMap = opacityMap
        self.normalMap = normalMap
        self.occlusionMap = occlusionMap
        self.emissiveMap = emissiveMap
    }
}
