import simd

/// Similarity transform applied to a contiguous range of splats in a
/// ``GaussianCloud`` by
/// ``GaussianRenderer/frame(texture:yaw:pitch:zoom:skybox:waterLevel:surface:lightStrength:settings:time:hour:interactive:scene:background:transforms:framingBounds:animated:)``.
///
/// The transform is `world = scale * R(rotation) * local + translation`,
/// where `rotation` is a unit quaternion in `w, x, y, z` order. Only
/// similarity transforms (translation, rotation, and uniform `scale`) are
/// supported: non-uniform scale cannot be represented in the splat
/// quaternion/scale parameterization used by `Gaussian.metal`.
///
/// Instances are immutable value types. Construction is nonthrowing;
/// ``GaussianRenderer`` validates at frame time that every transform is
/// finite, `rotation` is unit length, `scale` is strictly positive, and —
/// when the transform list is non-empty — that the `range` values partition
/// the whole cloud (`0..<count`) in order without gaps or overlaps, throwing
/// ``GaussianRenderer/Failure`` otherwise.
public struct GaussianTransform: Equatable, Sendable {
    /// Contiguous splat ordinal range this transform applies to, in
    /// `0..<GaussianCloud/count`.
    public let range: Range<Int>

    /// World-space translation applied after rotation and uniform scale.
    public let translation: SIMD3<Float>

    /// Unit rotation quaternion in `w, x, y, z` order.
    public let rotation: SIMD4<Float>

    /// Strictly positive uniform scale factor.
    public let scale: Float

    /// Creates a transform for a contiguous splat range.
    ///
    /// - Parameters:
    ///   - range: Splat ordinal range to transform.
    ///   - translation: World-space translation. Defaults to zero.
    ///   - rotation: Unit `wxyz` quaternion. Defaults to identity
    ///     `(1, 0, 0, 0)`.
    ///   - scale: Uniform scale factor. Defaults to `1`.
    public init(range: Range<Int>,
                translation: SIMD3<Float> = .zero,
                rotation: SIMD4<Float> = SIMD4(1, 0, 0, 0),
                scale: Float = 1) {
        self.range = range
        self.translation = translation
        self.rotation = rotation
        self.scale = scale
    }
}
