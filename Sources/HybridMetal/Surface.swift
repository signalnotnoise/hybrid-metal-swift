/// Ground plane and reflection mode drawn beneath the scene when `skybox` is enabled.
///
/// Only ``GaussianEnvironment/World/earth`` renders ground or water planes;
/// other worlds force `.sky`.
///
/// - Important: Raw integer values (`0...4`) form a binary ABI contract with
///   `enum SurfaceID` in `Gaussian.metal` (`SkyOnly`, `Water`, `Ground`,
///   `Sand`, `Grass`). Do not reorder or renumber cases without updating the
///   shader in the same commit.
public enum Surface: Int, CaseIterable, Sendable {
    /// Sky backdrop only with no ground plane or shadow/reflection pass.
    case sky
    /// Animated rippled water plane with half-resolution mirrored reflections.
    case water
    /// Neutral stone/ground plane receiving half-resolution projected shadows.
    case ground
    /// Warm sand plane receiving half-resolution projected shadows.
    case sand
    /// Grass plane receiving half-resolution projected shadows.
    case grass
}
