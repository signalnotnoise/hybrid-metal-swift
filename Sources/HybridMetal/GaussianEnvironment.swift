import simd

/// Backdrop and lighting configuration used when `skybox: true` is passed to ``GaussianRenderer/frame(texture:yaw:pitch:zoom:skybox:waterLevel:surface:lightStrength:settings:time:hour:interactive:scene:background:transforms:framingBounds:animated:)``.
///
/// Values are equatable and `Sendable`. Earth-specific solar progression and
/// ground planes are controlled by the `hour`, `surface`, and `lightStrength`
/// parameters of `frame(...)`; ``nebulaColor``, ``starDensity``, ``planet``,
/// ``planetRadius``, ``sunIntensity``, and ``ambientLight`` apply when
/// ``world`` is ``World/space``.
public struct GaussianEnvironment: Equatable, Sendable {
    /// Environment backdrop family rendered behind the foreground layer.
    public enum World: String, CaseIterable, Sendable {
        /// Dynamic day/twilight/night sky with sun, moon, clouds, and optional
        /// ground or water plane.
        case earth
        /// Deep-space starfield, nebula band, key star, and optional planet.
        case space
        /// Neutral radial studio gradient with no ground plane.
        case studio
        /// Flat black backdrop with no ground plane.
        case void
    }

    /// Selected backdrop world. Defaults to ``World/earth``.
    public var world: World = .earth

    /// Star cell density threshold used by ``World/space``. Defaults to `0.85`.
    public var starDensity: Float = 0.85

    /// Linear RGB tint for the galactic nebula lane in ``World/space``.
    public var nebulaColor = SIMD3<Float>(84, 43, 136) / 255

    /// Whether ``World/space`` renders a lit planet sphere occluding stars.
    public var planet = true

    /// Apparent radius of the planet sphere in ``World/space`` units.
    public var planetRadius: Float = 0.26

    /// Direct solar key light multiplier in ``World/space``.
    public var sunIntensity: Float = 1.4

    /// Ambient fill multiplier in ``World/space``.
    public var ambientLight: Float = 0.35

    /// Creates an environment configuration initialized to default values.
    public init() {}
}
