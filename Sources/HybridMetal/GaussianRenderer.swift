import Foundation
import Metal
import simd
import Accelerate

/// Metal renderer that composites opaque triangle meshes and translucent 3D
/// Gaussian splats into a caller-supplied `BGRA8Unorm` 2D texture.
///
/// Pipeline states, the Gaussian input buffers, and private scratch buffers
/// (`bins`, `order`, `projected`, `arguments`) are allocated once at
/// initialization. Mutable GPU buffer caches (`meshes`) and cached interactive
/// skybox layers (`layers`) are isolated to `@MainActor`.
///
/// `GaussianRenderer` is intentionally **not** `Sendable`: initialize it off
/// the main actor via ``prepare(_:)`` or ``empty()``, which return
/// `sending GaussianRenderer`, then drive frame encoding on `@MainActor`. All
/// work is encoded on a single internal `MTLCommandQueue`, so the caller must
/// commit returned `MTLCommandBuffer`s in order to serialize scratch-buffer
/// reuse across frames.
nonisolated public final class GaussianRenderer {
    /// Error thrown for invalid inputs, missing Metal support, buffer limits,
    /// or command-encoding failures.
    public struct Failure: LocalizedError {
        /// Human-readable description of the failure.
        public let errorDescription: String?

        /// Creates a failure with the given diagnostic message.
        ///
        /// - Parameter message: Description exposed via `errorDescription`.
        public init(_ message: String) { errorDescription = message }
    }

    /// Metal device backing all pipelines, buffers, and command encoding.
    /// Render target textures passed to ``frame(texture:yaw:pitch:zoom:skybox:waterLevel:surface:lightStrength:settings:time:hour:interactive:scene:background:)``
    /// must belong to this device.
    public let device: MTLDevice
    private let queue: MTLCommandQueue
    private let inputs: [MTLBuffer]
    private let bins, order, projected, arguments: MTLBuffer
    private let project, scan, sort: MTLComputePipelineState
    private let render, sky, triangles, depthSplats: MTLRenderPipelineState
    private let readDepth, writeDepth: MTLDepthStencilState
    private let count: Int
    private let coefficients: Float
    /// Minimum and maximum XYZ bounds of the Gaussian cloud computed at
    /// initialization via Accelerate. For an empty renderer created with
    /// ``empty()``, both bounds are `(0, 0, 0)` and are ignored once any
    /// ``Mesh`` is supplied to ``bounds(_:)``.
    public let minimum, maximum: SIMD3<Float>

    /// Builds pipelines and uploads a ``GaussianCloud`` onto the default Metal
    /// device off the caller's actor.
    ///
    /// - Parameter data: Validated Gaussian attributes to upload.
    /// - Returns: A newly initialized renderer whose ownership transfers cleanly
    ///   to the caller (`sending GaussianRenderer`).
    /// - Throws: `CancellationError` if the task is cancelled before completion,
    ///   or ``Failure`` if no Metal device is available, the shader resource
    ///   cannot be loaded, `count * (shDegree + 1)²` exceeds `UInt32.max`, or
    ///   required buffers exceed `MTLDevice.maxBufferLength`.
    @concurrent public static func prepare(_ data: GaussianCloud) async throws -> sending GaussianRenderer {
        try Task.checkCancellation()
        return try GaussianRenderer(data)
    }

    /// Builds a renderer with no Gaussian splats for triangle-only scenes off
    /// the caller's actor.
    ///
    /// Internally allocates a single zero-opacity placeholder splat to keep
    /// GPU buffers non-empty; ``frame(texture:yaw:pitch:zoom:skybox:waterLevel:surface:lightStrength:settings:time:hour:interactive:scene:background:)``
    /// skips the splat compute and draw passes when no splats are present.
    ///
    /// - Returns: A newly initialized renderer whose ownership transfers cleanly
    ///   to the caller (`sending GaussianRenderer`).
    /// - Throws: ``Failure`` if no Metal device is available, pipelines fail to
    ///   compile, or placeholder buffers cannot be allocated.
    @concurrent public static func empty() async throws -> sending GaussianRenderer {
        try GaussianRenderer(nil)
    }

    private init(_ source: GaussianCloud?) throws {
        let data = try source ?? GaussianCloud(xyz: [0,0,0], scaling: [1,1,1],
            quaternion: [1,0,0,0], opacity: [0], rgbSH: [0,0,0], shDegree: 0)
        guard data.count > 0, data.shDegree <= 3 else { throw Failure("Empty or unsupported Gaussian data.") }
        guard let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else {
            throw Failure("A Metal device is required to preview splats.")
        }
        self.device = gpu
        self.queue = queue
        count = source?.count ?? 0
        let coeffCount = (data.shDegree + 1) * (data.shDegree + 1)
        let memoryError = Failure("Insufficient GPU memory for this splat preview.")
        guard UInt64(data.count) * UInt64(coeffCount) <= UInt64(UInt32.max) else { throw memoryError }
        coefficients = Float(coeffCount)
        var low = SIMD3<Float>.zero, high = low
        data.xyz.withUnsafeBufferPointer { xyz in
            guard let start = xyz.baseAddress else { return }
            for i in 0..<3 {
                vDSP_minv(start + i, 3, &low[i], vDSP_Length(data.count))
                vDSP_maxv(start + i, 3, &high[i], vDSP_Length(data.count))
            }
        }
        minimum = low
        maximum = high
        let library: MTLLibrary
        // Xcode compiles Metal resources. Command-line SwiftPM copies the source.
        if let url = Bundle.module.url(forResource: "Gaussian", withExtension: "metal") {
            library = try gpu.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: nil)
        } else {
            library = try gpu.makeDefaultLibrary(bundle: .module)
        }
        func function(_ name: String) throws -> MTLFunction {
            guard let fn = library.makeFunction(name: name) else { throw Failure("Missing Metal function \(name).") }
            return fn
        }
        project = try gpu.makeComputePipelineState(function: function("projectGaussians"))
        scan = try gpu.makeComputePipelineState(function: function("scanGaussians"))
        sort = try gpu.makeComputePipelineState(function: function("orderGaussians"))
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = try function("gaussianVertex")
        descriptor.fragmentFunction = try function("gaussianFragment")
        let target = descriptor.colorAttachments[0]!
        target.pixelFormat = .bgra8Unorm
        target.isBlendingEnabled = true
        target.sourceRGBBlendFactor = .one
        target.sourceAlphaBlendFactor = .one
        target.destinationRGBBlendFactor = .oneMinusSourceAlpha
        target.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        render = try gpu.makeRenderPipelineState(descriptor: descriptor)
        descriptor.depthAttachmentPixelFormat = .depth32Float
        depthSplats = try gpu.makeRenderPipelineState(descriptor: descriptor)
        descriptor.vertexFunction = try function("studioVertex")
        descriptor.fragmentFunction = try function("studioFragment")
        triangles = try gpu.makeRenderPipelineState(descriptor: descriptor)
        let depth = MTLDepthStencilDescriptor()
        depth.depthCompareFunction = .greaterEqual
        guard let read = gpu.makeDepthStencilState(descriptor: depth) else { throw memoryError }
        readDepth = read
        depth.isDepthWriteEnabled = true
        guard let write = gpu.makeDepthStencilState(descriptor: depth) else { throw memoryError }
        writeDepth = write
        descriptor.depthAttachmentPixelFormat = .invalid
        descriptor.vertexFunction = try function("duskVertex")
        descriptor.fragmentFunction = try function("duskSky")
        target.isBlendingEnabled = false
        sky = try gpu.makeRenderPipelineState(descriptor: descriptor)
        let maxBuffer = gpu.maxBufferLength
        inputs = try [data.xyz, data.scaling, data.quaternion, data.opacity, data.rgbSH].map { values in
            try Task.checkCancellation()
            return try values.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress,
                      bytes.count <= maxBuffer,
                      let buffer = gpu.makeBuffer(bytes: base, length: bytes.count, options: .storageModeShared)
                else { throw memoryError }
                return buffer
            }
        }
        func scratch(_ bytes: Int) throws -> MTLBuffer {
            guard bytes > 0, bytes <= maxBuffer,
                  let buffer = gpu.makeBuffer(length: bytes, options: .storageModePrivate) else { throw memoryError }
            return buffer
        }
        bins = try scratch(65536 * 4)
        order = try scratch(data.count * 4)
        projected = try scratch(data.count * 48) // Projected in Gaussian.metal
        arguments = try scratch(MemoryLayout<MTLDrawPrimitivesIndirectArguments>.stride)
    }

    /// Opaque triangle mesh instance referencing a shared ``TriangleGeometry``.
    ///
    /// Local bounding corners are transformed through `model` at initialization
    /// using the same matrix multiplication performed by `studioVertex` in
    /// `Gaussian.metal`, producing world-space ``low`` and ``high`` bounds for
    /// camera framing.
    public struct Mesh {
        /// Caller-assigned instance identifier.
        public let id: UUID

        /// Geometry provider cached in the renderer by `ObjectIdentifier`.
        public let geometry: any TriangleGeometry

        /// Model-to-world transform matrix applied in the vertex shader and to
        /// the bounding box corners.
        public let model: simd_float4x4

        /// Reference anchor point for the instance (defaults to `model`'s
        /// translation column).
        public let anchor: SIMD3<Float>

        /// Metadata scale factor preserved for caller use.
        public let scale: Float

        /// World-space axis-aligned bounding box minimum and maximum computed
        /// by transforming all eight corners of the local box by `model`.
        public let low, high: SIMD3<Float>

        /// Creates a mesh instance and computes its transformed world bounds.
        ///
        /// - Parameters:
        ///   - id: Instance identifier. Defaults to a new `UUID`.
        ///   - geometry: Geometry provider whose buffers are cached by identity.
        ///   - a: Local-space bounding box minimum corner.
        ///   - b: Local-space bounding box maximum corner.
        ///   - model: Model-to-world transform matrix. Defaults to identity.
        ///   - anchor: Optional anchor point; defaults to the translation
        ///     column of `model`.
        ///   - scale: Optional caller metadata scale. Defaults to `1`.
        public init(id: UUID = UUID(), geometry: any TriangleGeometry,
                    minimum a: SIMD3<Float>, maximum b: SIMD3<Float>,
                    model: simd_float4x4 = matrix_identity_float4x4,
                    anchor: SIMD3<Float>? = nil, scale: Float = 1) {
            self.id = id
            self.geometry = geometry
            self.model = model
            self.anchor = anchor ?? SIMD3(model.columns.3.x, model.columns.3.y, model.columns.3.z)
            self.scale = scale
            var lo = SIMD3<Float>(repeating: .infinity), hi = -lo
            for x in [a.x,b.x] {
                for y in [a.y,b.y] {
                    for z in [a.z,b.z] {
                        let v = model * SIMD4(Float(x),Float(y),Float(z),1)
                        let point = SIMD3(v.x,v.y,v.z)
                        lo = simd_min(lo, point)
                        hi = simd_max(hi, point)
                    }
                }
            }
            low = lo
            high = hi
        }
    }

    private struct Buffers {
        let geometry: any TriangleGeometry
        let vertices, indices: MTLBuffer
        let colors: MTLBuffer?
        let count: Int
    }
    @MainActor private var meshes: [ObjectIdentifier: Buffers] = [:]

    /// Releases all cached triangle GPU buffers and cached interactive skybox
    /// foreground/reflection textures.
    @MainActor public func discardViewportCache() {
        meshes.removeAll()
        layers = nil
    }

    /// Computes the combined world-space axis-aligned bounds of the Gaussian
    /// cloud (when non-empty) and the provided mesh instances.
    ///
    /// - Parameter scene: Mesh instances to include in the bounds.
    /// - Returns: A `(minimum, maximum)` pair in world space. For an empty
    ///   renderer with an empty `scene`, returns `(minimum, maximum)` (`(0, 0, 0)`).
    @MainActor public func bounds(_ scene: [Mesh]) -> (SIMD3<Float>, SIMD3<Float>) {
        var low = count == 0 ? scene.first?.low ?? minimum : minimum
        var high = count == 0 ? scene.first?.high ?? maximum : maximum
        for mesh in scene {
            low = simd_min(low, mesh.low)
            high = simd_max(high, mesh.high)
        }
        return (low, high)
    }

    @MainActor private func buffers(_ geometry: any TriangleGeometry) throws -> Buffers {
        let key = ObjectIdentifier(geometry)
        if let cached = meshes[key] { return cached }
        let data = try geometry.triangleData()
        func upload(_ bytes: Data) throws -> MTLBuffer {
            try bytes.withUnsafeBytes { raw in
                guard let address = raw.baseAddress, raw.count <= device.maxBufferLength,
                      let buffer = device.makeBuffer(bytes: address, length: raw.count, options: .storageModeShared)
                else { throw Failure("Insufficient memory for triangle buffers.") }
                return buffer
            }
        }
        let result = try Buffers(geometry: geometry, vertices: upload(data.positions), indices: upload(data.indices),
                                 colors: data.colors.map(upload), count: data.indices.count / 4)
        meshes[key] = result
        return result
    }

    // The display commits in order on the main actor. Offscreen captures never
    // publish textures into this cache or displace the interactive camera.
    @MainActor private var layers: (camera: [SIMD4<Float>], scene: [Mesh], city: MTLTexture, reflection: MTLTexture)?

    /// Encodes a single rendered frame into `texture` and returns the
    /// uncommitted command buffer.
    ///
    /// The orbit camera uses Z-up world coordinates, begins on `+X`, looks at
    /// the center of ``bounds(_:)``, and orbits around `+Z`. Depth testing uses
    /// reversed-Z (`greaterEqual`, near plane `0.001 * radius / depth`):
    /// opaque triangles write depth first, then sorted translucent splats test
    /// against that depth using each splat's center depth.
    ///
    /// When `skybox` is `true`, the foreground renders into an offscreen
    /// transparent texture (with an optional half-resolution mirrored
    /// reflection or shadow pass for ``GaussianEnvironment/World/earth``) and
    /// composites through `duskSky`. When `interactive` is `true`, solar
    /// shading on foreground layers quantizes to five-minute increments and
    /// reuses cached layers while camera uniforms, geometry identities, and
    /// model matrices match; leave `interactive` at `false` for independent
    /// offscreen captures so they neither read nor overwrite the cache.
    ///
    /// Side effects: prunes cached mesh buffers whose geometry identity is no
    /// longer in `scene`, lazily uploads newly seen ``TriangleGeometry``
    /// payloads, and updates the interactive layer cache when `interactive` is
    /// `true`. The caller owns scheduling and must commit returned command
    /// buffers in order.
    ///
    /// - Parameters:
    ///   - texture: Target 2D texture with pixel format `.bgra8Unorm` created
    ///     on ``device``.
    ///   - yaw: Azimuth orbit angle around `+Z` in radians. Defaults to `0`.
    ///   - pitch: Elevation orbit angle in radians. Defaults to `0`.
    ///   - zoom: Positive finite zoom multiplier. Defaults to `1`.
    ///   - skybox: Whether to render the ``GaussianEnvironment`` backdrop and
    ///     optional ground/water composite. Defaults to `false`.
    ///   - waterLevel: Normalized waterline height relative to scene height
    ///     when `surface` is `.water` on Earth. Defaults to `0.12`.
    ///   - surface: Requested ground/water mode (honored only when `skybox` is
    ///     `true` and `settings.world == .earth`). Defaults to `.ground`.
    ///   - lightStrength: Earth solar lighting and shadow strength. Defaults to
    ///     `0.75`.
    ///   - settings: Environment preset configuration. Defaults to
    ///     `GaussianEnvironment()`.
    ///   - time: Continuous animation time in seconds for water ripples.
    ///     Defaults to `0`.
    ///   - hour: Simulated solar clock hour (`0...24`). Defaults to `18`.
    ///   - interactive: Whether to enable five-minute shading quantization and
    ///     foreground/reflection layer caching. Defaults to `false`.
    ///   - scene: Opaque mesh instances to draw alongside the Gaussian cloud.
    ///   - background: Clear color used when `skybox` is `false`.
    /// - Returns: An uncommitted `MTLCommandBuffer` ready to present and commit
    ///   in order.
    /// - Throws: ``Failure`` if `texture` is not a 2D `.bgra8Unorm` texture on
    ///   ``device``, if `zoom` is non-finite or non-positive, if mesh upload
    ///   fails, or if Metal cannot allocate scratch textures or encoders.
    @MainActor public func frame(texture: MTLTexture, yaw: Float = 0, pitch: Float = 0, zoom: Float = 1,
               skybox: Bool = false, waterLevel: Float = 0.12,
               surface requestedSurface: Surface = .ground, lightStrength: Float = 0.75,
               settings: GaussianEnvironment = .init(),
               time: Float = 0, hour: Float = 18, interactive: Bool = false,
               scene: [Mesh] = [], background: MTLClearColor = MTLClearColorMake(0, 0, 0, 1)) throws -> MTLCommandBuffer {
        guard texture.device === device, texture.pixelFormat == .bgra8Unorm,
              texture.textureType == .type2D, zoom.isFinite, zoom > 0 else {
            throw Failure("Expected a BGRA8Unorm 2D target on the renderer device and positive zoom.")
        }
        let failure = Failure("Could not encode the frame.")
        guard let cmd = queue.makeCommandBuffer() else { throw failure }
        let (minimum, maximum) = bounds(scene)
        let center = (minimum + maximum) * 0.5
        let radius = max(simd_length(maximum - minimum) * 0.5, 0.01)
        let keys = Set(scene.map { ObjectIdentifier($0.geometry) })
        meshes = meshes.filter { keys.contains($0.key) }
        let draws = try scene.map { ($0.model, try buffers($0.geometry)) }
        // World coordinates use Z up. Start on the positive X axis and orbit around Z.
        let right = SIMD3<Float>(-sin(yaw), cos(yaw), 0)
        let back = SIMD3<Float>(cos(yaw)*cos(pitch), sin(yaw)*cos(pitch), sin(pitch))
        let width = Float(texture.width), height = Float(texture.height)
        // Limit the waterline to the bottom of even a very shallow scene.
        let surface: Surface = settings.world == .earth ? requestedSurface : .sky
        let waterScale = skybox && surface == .water ? min(radius, maximum.z - minimum.z) : 0
        let waterZ = minimum.z - center.z + waterScale * waterLevel
        // Refresh splat shading and projected shadows every five simulated minutes
        // during playback. Sky and waves remain continuous between updates.
        let lightingHour = interactive && lightStrength > 0 ? (hour * 12).rounded() / 12 : hour
        let angle = (lightingHour - 6) * .pi / 12
        let sun = SIMD3<Float>(0.96, -0.28, 0) * cos(angle) + SIMD3<Float>(0.168, 0.576, 0.8) * sin(angle)
        let space = skybox && settings.world == .space
        let strength = skybox && settings.world == .earth ? lightStrength : 0
        var camera: [SIMD4<Float>] = [
            SIMD4(right, waterScale), SIMD4(simd_cross(back, right), waterZ), SIMD4(back, radius * 2.6 / zoom),
            SIMD4(center, radius), SIMD4(width, height, min(width, height) * 1.1, coefficients),
            SIMD4(strength > 0 ? sun : .zero, strength), SIMD4(Float(surface.rawValue), 0, 0, 0),
            space ? SIMD4(1, settings.sunIntensity, settings.ambientLight, 0) : .zero
        ]
        func drawScene(into target: MTLTexture, clearColor: MTLClearColor) throws {
            func compute(_ pipeline: MTLComputePipelineState, _ buffers: [MTLBuffer], _ threads: Int) throws {
                guard let encoder = cmd.makeComputeCommandEncoder() else { throw failure }
                encoder.setComputePipelineState(pipeline)
                for (index, buffer) in buffers.enumerated() {
                    encoder.setBuffer(buffer, offset: 0, index: index)
                }
                if pipeline === project {
                    camera.withUnsafeBytes { raw in
                        encoder.setBytes(raw.baseAddress!, length: raw.count, index: 7)
                    }
                }
                encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                encoder.endEncoding()
            }
            if count > 0 {
                guard let clear = cmd.makeBlitCommandEncoder() else { throw failure }
                clear.fill(buffer: bins, range: 0..<bins.length, value: 0)
                clear.endEncoding()
                try compute(project, inputs + [projected, bins], count)
                try compute(scan, [bins, arguments], 256)
                try compute(sort, [projected, bins, order], count)
            }
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].clearColor = clearColor
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            if !draws.isEmpty {
                let depth = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float,
                    width: target.width, height: target.height, mipmapped: false)
                depth.storageMode = .private
                depth.usage = .renderTarget
                guard let texture = device.makeTexture(descriptor: depth) else { throw failure }
                pass.depthAttachment.texture = texture
                pass.depthAttachment.clearDepth = 0
                pass.depthAttachment.loadAction = .clear
                pass.depthAttachment.storeAction = .dontCare
            }
            guard let encoder = cmd.makeRenderCommandEncoder(descriptor: pass) else { throw failure }
            defer { encoder.endEncoding() }
            if !draws.isEmpty {
                encoder.setDepthStencilState(writeDepth)
                encoder.setRenderPipelineState(triangles)
                camera.withUnsafeBytes { raw in
                    encoder.setVertexBytes(raw.baseAddress!, length: raw.count, index: 3)
                    encoder.setFragmentBytes(raw.baseAddress!, length: raw.count, index: 0)
                }
                for (matrix, data) in draws {
                    var model = matrix
                    var colored: UInt32 = data.colors == nil ? 0 : 1
                    encoder.setVertexBuffer(data.vertices, offset: 0, index: 0)
                    encoder.setVertexBuffer(data.colors ?? data.vertices, offset: 0, index: 1)
                    encoder.setVertexBytes(&model, length: 64, index: 2)
                    encoder.setVertexBytes(&colored, length: 4, index: 4)
                    encoder.drawIndexedPrimitives(type: .triangle, indexCount: data.count, indexType: .uint32,
                                                  indexBuffer: data.indices, indexBufferOffset: 0)
                }
                encoder.setDepthStencilState(readDepth)
            }
            guard count > 0 else { return }
            encoder.setRenderPipelineState(draws.isEmpty ? render : depthSplats)
            encoder.setVertexBuffer(projected, offset: 0, index: 0)
            encoder.setVertexBuffer(order, offset: 0, index: 1)
            encoder.drawPrimitives(type: .triangleStrip, indirectBuffer: arguments, indirectBufferOffset: 0)
        }
        guard skybox else {
            if interactive { layers = nil }
            try drawScene(into: texture, clearColor: background)
            return cmd
        }
        let city, reflection: MTLTexture
        if interactive, let layers, layers.camera == camera,
           layers.scene.elementsEqual(scene, by: { $0.geometry === $1.geometry && $0.model == $1.model }) {
            (city, reflection) = (layers.city, layers.reflection)
        } else {
            func layer(_ divisor: Int) throws -> MTLTexture {
                let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm,
                    width: max(1, texture.width / divisor), height: max(1, texture.height / divisor), mipmapped: false)
                descriptor.storageMode = .private
                descriptor.usage = [.renderTarget, .shaderRead]
                guard let target = device.makeTexture(descriptor: descriptor) else { throw failure }
                return target
            }
            let transparent = MTLClearColorMake(0, 0, 0, 0)
            city = try layer(1)
            try drawScene(into: city, clearColor: transparent)
            if surface == .sky || (surface != .water && strength == 0) {
                reflection = city // Unused texture slot.
            } else {
                reflection = try layer(2)
                let original = camera
                if surface == .water {
                    // Evaluate view-dependent SH from the reflected eye.
                    camera[1].z.negate()
                    camera[2].z.negate()
                    camera[3].z += 2 * waterZ
                    camera[1].w = -waterZ
                } else {
                    camera[6].y = 1 // Reuse the half-resolution pass for ground shadows.
                }
                camera[4] = SIMD4(Float(reflection.width), Float(reflection.height), camera[4].z / 2, coefficients)
                try drawScene(into: reflection, clearColor: transparent)
                camera = original
            }
        }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = texture
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = cmd.makeRenderCommandEncoder(descriptor: pass) else { throw failure }
        encoder.setRenderPipelineState(sky)
        encoder.setFragmentTexture(city, index: 0)
        encoder.setFragmentTexture(reflection, index: 1)
        camera.withUnsafeBytes { raw in
            encoder.setFragmentBytes(raw.baseAddress!, length: raw.count, index: 0)
        }
        // The solar direction follows a tilted path from east (+X) to west (−X).
        let phase = (hour - 6) * .pi / 12
        // Keep background-only settings outside the splat layer cache key.
        let backdrop: Float
        switch settings.world {
        case .earth: backdrop = 0
        case .space: backdrop = 1
        case .studio: backdrop = 2
        case .void: backdrop = 3
        }
        let uniforms = [SIMD4(time, cos(phase), sin(phase), backdrop),
                        SIMD4(settings.nebulaColor, settings.starDensity),
                        SIMD4<Float>(settings.planet ? settings.planetRadius : 0, 0, 0, 0)]
        uniforms.withUnsafeBytes { bytes in
            encoder.setFragmentBytes(bytes.baseAddress!, length: bytes.count, index: 1)
        }
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        if interactive { layers = (camera, scene, city, reflection) }
        return cmd
    }
}
