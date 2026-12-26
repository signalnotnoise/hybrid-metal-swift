import Foundation
import Metal
import simd
import Accelerate
import ImageIO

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
    /// Render target textures passed to ``frame(texture:yaw:pitch:zoom:skybox:waterLevel:surface:lightStrength:settings:time:hour:interactive:scene:background:transforms:framingBounds:animated:)``
    /// must belong to this device.
    public let device: MTLDevice
    private let queue: MTLCommandQueue
    private let inputs: [MTLBuffer]
    private let bins, order, projected, sortKeys, arguments: MTLBuffer
    private let project, projectShadow, scan, sort: MTLComputePipelineState
    private let prepareOcc, buildTileRaw, buildTileSafe, cullOccSlice, accumOccSlice: MTLComputePipelineState
    private let countAlive, scanAlive, compactAlive: MTLComputePipelineState
    private let render, shadow, depthShadow, sky, triangles, pbrOpaque, pbrBlend, depthSplats: MTLRenderPipelineState
    private let fallbackWhite, fallbackWhiteSRGB, fallbackNormal: MTLTexture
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
        return try GaussianRenderer([data])
    }

    /// Builds pipelines and uploads multiple ``GaussianCloud`` parts into a
    /// single contiguous GPU layout off the caller's actor without concatenating
    /// host-side float arrays.
    ///
    /// Parts are packed in array order so callers can address each part as a
    /// contiguous `Range<Int>` in ``frame(texture:yaw:pitch:zoom:skybox:waterLevel:surface:lightStrength:settings:time:hour:interactive:scene:background:transforms:framingBounds:animated:)``.
    /// Spherical harmonic coefficients are converted directly to `Float16`
    /// (`packed_half3`, clamped to `±65504`) during upload, halving GPU SH
    /// memory compared to `Float32`.
    ///
    /// - Parameter clouds: Non-empty array of validated Gaussian clouds sharing
    ///   the same ``GaussianCloud/shDegree``.
    /// - Returns: A newly initialized renderer whose ownership transfers cleanly
    ///   to the caller (`sending GaussianRenderer`).
    /// - Throws: `CancellationError` if the task is cancelled before completion,
    ///   or ``Failure`` if `clouds` is empty, parts have mismatched SH degrees,
    ///   no Metal device is available, the shader resource cannot be loaded,
    ///   `totalCount * (shDegree + 1)²` exceeds `UInt32.max`, or required
    ///   buffers exceed `MTLDevice.maxBufferLength`.
    @concurrent public static func prepare(_ clouds: [GaussianCloud]) async throws -> sending GaussianRenderer {
        try Task.checkCancellation()
        return try GaussianRenderer(clouds)
    }

    /// Builds a renderer with no Gaussian splats for triangle-only scenes off
    /// the caller's actor.
    ///
    /// Internally allocates a single zero-opacity placeholder splat to keep
    /// GPU buffers non-empty; ``frame(texture:yaw:pitch:zoom:skybox:waterLevel:surface:lightStrength:settings:time:hour:interactive:scene:background:transforms:framingBounds:animated:)``
    /// skips the splat compute and draw passes when no splats are present.
    ///
    /// - Returns: A newly initialized renderer whose ownership transfers cleanly
    ///   to the caller (`sending GaussianRenderer`).
    /// - Throws: ``Failure`` if no Metal device is available, pipelines fail to
    ///   compile, or placeholder buffers cannot be allocated.
    @concurrent public static func empty() async throws -> sending GaussianRenderer {
        try GaussianRenderer(nil)
    }

    private static func writeHalfSH(from source: [Float], into destination: UnsafeMutableRawPointer) throws {
        let chunkSize = 1 << 20 // 4 MiB in / 2 MiB out
        try source.withUnsafeBufferPointer { raw in
            guard let base = raw.baseAddress else { return }
            var offset = 0
            while offset < raw.count {
                try Task.checkCancellation()
                let length = min(chunkSize, raw.count - offset)
                let srcPtr = base.advanced(by: offset)
                var minValue: Float = 0
                var maxValue: Float = 0
                vDSP_minv(srcPtr, 1, &minValue, vDSP_Length(length))
                vDSP_maxv(srcPtr, 1, &maxValue, vDSP_Length(length))
                let dstPtr = destination.advanced(by: offset * MemoryLayout<Float16>.stride)
                var converted = false
                if minValue >= -65504, maxValue <= 65504 {
                    var srcBuf = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: srcPtr),
                        height: 1,
                        width: vImagePixelCount(length),
                        rowBytes: length * MemoryLayout<Float>.stride
                    )
                    var dstBuf = vImage_Buffer(
                        data: dstPtr,
                        height: 1,
                        width: vImagePixelCount(length),
                        rowBytes: length * MemoryLayout<Float16>.stride
                    )
                    converted = vImageConvert_PlanarFtoPlanar16F(
                        &srcBuf, &dstBuf, vImage_Flags(kvImageNoFlags)
                    ) == kvImageNoError
                }
                if !converted {
                    let halfOut = dstPtr.assumingMemoryBound(to: Float16.self)
                    for i in 0..<length {
                        let clamped = min(max(srcPtr[i], -65504), 65504)
                        halfOut[i] = Float16(clamped)
                    }
                }
                offset += length
            }
        }
    }

    private init(_ sources: [GaussianCloud]?) throws {
        let clouds: [GaussianCloud]
        if let sources {
            guard !sources.isEmpty else { throw Failure("Empty or unsupported Gaussian data.") }
            clouds = sources
        } else {
            clouds = [try GaussianCloud(xyz: [0,0,0], scaling: [1,1,1],
                quaternion: [1,0,0,0], opacity: [0], rgbSH: [0,0,0], shDegree: 0)]
        }
        let shDegree = clouds[0].shDegree
        guard shDegree <= 3 else { throw Failure("Empty or unsupported Gaussian data.") }
        guard clouds.allSatisfy({ $0.shDegree == shDegree }) else {
            throw Failure("Incompatible Gaussian spherical harmonic degrees.")
        }
        let memoryError = Failure("Insufficient GPU memory for this splat preview.")
        var totalCount = 0
        for cloud in clouds {
            let (next, overflow) = totalCount.addingReportingOverflow(cloud.count)
            guard !overflow else { throw memoryError }
            totalCount = next
        }
        guard totalCount > 0, totalCount <= Int(UInt32.max) else {
            throw Failure("Empty or unsupported Gaussian data.")
        }
        guard let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else {
            throw Failure("A Metal device is required to preview splats.")
        }
        self.device = gpu
        self.queue = queue
        count = sources == nil ? 0 : totalCount
        let coeffCount = (shDegree + 1) * (shDegree + 1)
        guard UInt64(totalCount) * UInt64(coeffCount) <= UInt64(UInt32.max) else { throw memoryError }
        coefficients = Float(coeffCount)
        var low = SIMD3<Float>(repeating: .infinity), high = -low
        for cloud in clouds {
            cloud.xyz.withUnsafeBufferPointer { xyz in
                guard let start = xyz.baseAddress else { return }
                var partLow = SIMD3<Float>.zero, partHigh = partLow
                for i in 0..<3 {
                    vDSP_minv(start + i, 3, &partLow[i], vDSP_Length(cloud.count))
                    vDSP_maxv(start + i, 3, &partHigh[i], vDSP_Length(cloud.count))
                }
                low = simd_min(low, partLow)
                high = simd_max(high, partHigh)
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
        func projection(compactShadow: Bool) throws -> MTLComputePipelineState {
            var compact = compactShadow
            let constants = MTLFunctionConstantValues()
            constants.setConstantValue(&compact, type: .bool, index: 0)
            let kernel = try library.makeFunction(name: "projectGaussians", constantValues: constants)
            return try gpu.makeComputePipelineState(function: kernel)
        }
        project = try projection(compactShadow: false)
        projectShadow = try projection(compactShadow: true)
        scan = try gpu.makeComputePipelineState(function: function("scanGaussians"))
        sort = try gpu.makeComputePipelineState(function: function("orderGaussians"))
        prepareOcc = try gpu.makeComputePipelineState(function: function("prepareOcclusion"))
        buildTileRaw = try gpu.makeComputePipelineState(function: function("buildTileRaw"))
        buildTileSafe = try gpu.makeComputePipelineState(function: function("buildTileSafe"))
        cullOccSlice = try gpu.makeComputePipelineState(function: function("cullOccSlice"))
        accumOccSlice = try gpu.makeComputePipelineState(function: function("accumOccSlice"))
        countAlive = try gpu.makeComputePipelineState(function: function("countAliveBlocks"))
        scanAlive = try gpu.makeComputePipelineState(function: function("scanAliveBlocks"))
        compactAlive = try gpu.makeComputePipelineState(function: function("compactAlive"))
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
        descriptor.vertexFunction = try function("shadowVertex")
        target.writeMask = .alpha
        depthShadow = try gpu.makeRenderPipelineState(descriptor: descriptor)
        descriptor.depthAttachmentPixelFormat = .invalid
        shadow = try gpu.makeRenderPipelineState(descriptor: descriptor)
        descriptor.depthAttachmentPixelFormat = .depth32Float
        target.writeMask = .all
        descriptor.vertexFunction = try function("studioVertex")
        descriptor.fragmentFunction = try function("studioFragment")
        triangles = try gpu.makeRenderPipelineState(descriptor: descriptor)
        descriptor.vertexFunction = try function("pbrVertex")
        descriptor.fragmentFunction = try function("pbrFragment")
        target.isBlendingEnabled = false
        pbrOpaque = try gpu.makeRenderPipelineState(descriptor: descriptor)
        target.isBlendingEnabled = true
        target.sourceRGBBlendFactor = .one
        target.sourceAlphaBlendFactor = .one
        target.destinationRGBBlendFactor = .oneMinusSourceAlpha
        target.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        pbrBlend = try gpu.makeRenderPipelineState(descriptor: descriptor)
        target.isBlendingEnabled = false
        let fallbackDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false
        )
        #if os(macOS)
        fallbackDesc.storageMode = gpu.hasUnifiedMemory ? .shared : .managed
        #else
        fallbackDesc.storageMode = .shared
        #endif
        fallbackDesc.usage = [.shaderRead, .pixelFormatView]
        guard let whiteTex = gpu.makeTexture(descriptor: fallbackDesc),
              let whiteSRGB = whiteTex.makeTextureView(pixelFormat: .rgba8Unorm_srgb),
              let normalTex = gpu.makeTexture(descriptor: fallbackDesc) else { throw memoryError }
        let whitePixel: [UInt8] = [255, 255, 255, 255]
        let normalPixel: [UInt8] = [128, 128, 255, 255]
        whitePixel.withUnsafeBytes {
            whiteTex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 4)
        }
        normalPixel.withUnsafeBytes {
            normalTex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 4)
        }
        fallbackWhite = whiteTex
        fallbackWhiteSRGB = whiteSRGB
        fallbackNormal = normalTex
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
        func checkedBytes(_ elements: Int, stride: Int) throws -> Int {
            let (bytes, overflow) = elements.multipliedReportingOverflow(by: stride)
            guard !overflow, bytes > 0, bytes <= maxBuffer else { throw memoryError }
            return bytes
        }
        let xyzBytes = try checkedBytes(totalCount * 3, stride: MemoryLayout<Float>.stride)
        let scalingBytes = xyzBytes
        let quatBytes = try checkedBytes(totalCount * 4, stride: MemoryLayout<Float>.stride)
        let opacityBytes = try checkedBytes(totalCount, stride: MemoryLayout<Float>.stride)
        let shFloats = totalCount * coeffCount * 3
        let shBytes = try checkedBytes(shFloats, stride: MemoryLayout<Float16>.stride)
        func sharedBuffer(_ bytes: Int) throws -> MTLBuffer {
            guard bytes > 0, bytes <= maxBuffer,
                  let buffer = gpu.makeBuffer(length: bytes, options: .storageModeShared) else { throw memoryError }
            return buffer
        }
        let xyzBuffer = try sharedBuffer(xyzBytes)
        let scalingBuffer = try sharedBuffer(scalingBytes)
        let quatBuffer = try sharedBuffer(quatBytes)
        let opacityBuffer = try sharedBuffer(opacityBytes)
        let shBuffer = try sharedBuffer(shBytes)
        var xyzOffset = 0, scalingOffset = 0, quatOffset = 0, opacityOffset = 0, shOffset = 0
        func copyFloats(_ values: [Float], into buffer: MTLBuffer, offset: inout Int) {
            values.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress, bytes.count > 0 else { return }
                memcpy(buffer.contents().advanced(by: offset), base, bytes.count)
                offset += bytes.count
            }
        }
        for cloud in clouds {
            try Task.checkCancellation()
            copyFloats(cloud.xyz, into: xyzBuffer, offset: &xyzOffset)
            copyFloats(cloud.scaling, into: scalingBuffer, offset: &scalingOffset)
            copyFloats(cloud.quaternion, into: quatBuffer, offset: &quatOffset)
            copyFloats(cloud.opacity, into: opacityBuffer, offset: &opacityOffset)
            try Self.writeHalfSH(from: cloud.rgbSH, into: shBuffer.contents().advanced(by: shOffset))
            shOffset += cloud.rgbSH.count * MemoryLayout<Float16>.stride
        }
        inputs = [xyzBuffer, scalingBuffer, quatBuffer, opacityBuffer, shBuffer]
        func scratch(_ bytes: Int) throws -> MTLBuffer {
            guard bytes > 0, bytes <= maxBuffer,
                  let buffer = gpu.makeBuffer(length: bytes, options: .storageModePrivate) else { throw memoryError }
            return buffer
        }
        bins = try scratch(65536 * 4)
        order = try scratch(totalCount * 4)
        projected = try scratch(totalCount * 32) // Projected in Gaussian.metal
        sortKeys = try scratch(totalCount * 4)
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

    // Threshold treating 8-bit 255/255 alpha (and float rounding near 1.0) as solid in `.blend` mode.
    private static let pbrSolidAlpha: Float = 254.5 / 255.0

    // Mirrors `struct PBRMaterialUniform` in Gaussian.metal (64 bytes).
    private struct PBRMaterialUniform {
        var baseColorOpacity: SIMD4<Float>
        var mrAoNormal: SIMD4<Float>
        var emissiveCutoff: SIMD4<Float>
        var flags: SIMD4<UInt32>
    }
    private struct DecodedTexture {
        let linear: MTLTexture
        let srgb: MTLTexture
        let minChannel: SIMD4<UInt8>
        let maxChannel: SIMD4<UInt8>
        var needsMipmaps: Bool
    }
    private struct Submesh {
        let materialIndex: Int
        let indexOffset: Int
        let indexCount: Int
        let solidUniform: PBRMaterialUniform?
        let blendUniform: PBRMaterialUniform?
    }
    private struct Buffers {
        let vertices, indices: MTLBuffer
        let colors, normals, uvs, pbrScalars, emissive: MTLBuffer?
        let isPBR: Bool
        let faceVaryingUVs: Bool
        let materials: [TriangleMaterial]
        let submeshes: [Submesh]
        let count: Int
        let triangleCount: Int
        let byteSize: Int
    }
    private struct MeshEntry {
        let geometry: any TriangleGeometry
        let original: Buffers
        var textures: [DecodedTexture]
        var lods: [(geometricError: Float, buffers: Buffers)] = []
        var lodTask: Task<Void, Never>? = nil
        var lodBuilt = false
        var lastUsedFrame: UInt64 = 0
    }
    // Mirrors `struct GaussianTransform` in Gaussian.metal (three float4s).
    private struct TransformUniform {
        var translationScale: SIMD4<Float>
        var rotation: SIMD4<Float>
        var lod: SIMD4<Float>
    }
    private struct ProjectionState {
        var camera: [SIMD4<Float>] = []
        var transforms: [GaussianTransform] = []
        var snapshotRanges: [Range<Int>] = []
        var hasSnapshot = false
    }
    @MainActor private var meshes: [ObjectIdentifier: MeshEntry] = [:]
    @MainActor private var instanceLODLevels: [UUID: Int] = [:]
    @MainActor private var lodGeneration: UInt64 = 0
    @MainActor private var frameCounter: UInt64 = 0
    @MainActor var lastSelectedMeshLODs: [UUID: (level: Int, triangleCount: Int)] = [:]
    @MainActor var cachedMeshLODBytes: Int {
        meshes.values.reduce(0) { total, entry in
            total + entry.lods.reduce(0) { $0 + $1.buffers.byteSize }
        }
    }

    /// Adaptive mesh LOD policy applied to interactive triangle rendering.
    /// Changing the policy cancels in-flight background LOD builds, clears
    /// cached simplified GPU buffers, resets per-instance hysteresis state,
    /// and invalidates cached skybox layers without touching original geometry.
    @MainActor public var lodPolicy: MeshLODPolicy = .default {
        didSet {
            guard oldValue != lodPolicy else { return }
            lodGeneration &+= 1
            for key in meshes.keys {
                meshes[key]?.lodTask?.cancel()
                meshes[key]?.lodTask = nil
                meshes[key]?.lods.removeAll()
                meshes[key]?.lodBuilt = false
            }
            instanceLODLevels.removeAll()
            lastSelectedMeshLODs.removeAll()
            layers = nil
        }
    }

    /// Optional callback invoked on `@MainActor` when a background LOD chain
    /// finishes installing so paused display hosts (such as `MTKView` with
    /// `enableSetNeedsDisplay = true`) can request a redraw.
    @MainActor public var onMeshLODReady: (@MainActor () -> Void)?

    /// Releases all cached triangle GPU buffers, cancels in-flight mesh LOD
    /// builds, clears hysteresis state, and drops cached interactive skybox
    /// foreground/reflection textures.
    @MainActor public func discardViewportCache() {
        lodGeneration &+= 1
        for entry in meshes.values {
            entry.lodTask?.cancel()
        }
        meshes.removeAll()
        instanceLODLevels.removeAll()
        lastSelectedMeshLODs.removeAll()
        layers = nil
        depthTargets = [nil, nil]
        sortKeysSecondary = nil
        shadowCoverage = nil
        compactOrder = nil
        occCoverage = nil
        tileRaw = nil
        tileSafe = nil
        occMeta = nil
        projectionStates = [ProjectionState(), ProjectionState()]
        reflectionReuse = nil
    }

    /// Ensures `geometry` is uploaded and eagerly builds and installs its LOD
    /// chain off the main actor following ``lodPolicy``.
    ///
    /// Cancellation or a concurrent ``lodPolicy`` change /
    /// ``discardViewportCache()`` rejects stale results with
    /// `CancellationError`.
    @MainActor public func prebuildLOD(for geometry: any TriangleGeometry) async throws {
        let key = ObjectIdentifier(geometry)
        let sourceData: TriangleData
        if let existing = meshes[key] {
            sourceData = try existing.geometry.triangleData()
        } else {
            let data = try geometry.triangleData()
            let textures = try decodeTextures(data.textures)
            let original = try uploadBuffers(data, textures: textures)
            meshes[key] = MeshEntry(geometry: geometry, original: original, textures: textures, lastUsedFrame: frameCounter)
            sourceData = data
        }
        guard lodPolicy.enabled,
              let originalCount = meshes[key]?.original.triangleCount,
              originalCount >= lodPolicy.minimumTrianglesForLOD else {
            meshes[key]?.lodBuilt = true
            return
        }
        let policy = lodPolicy
        let generation = lodGeneration
        let chain = try await MeshSimplifier.buildLODChain(for: sourceData, policy: policy)
        try Task.checkCancellation()
        guard lodGeneration == generation, lodPolicy == policy, meshes[key] != nil else {
            throw CancellationError()
        }
        try installLODChain(chain, forKey: key)
    }

    /// Installs a caller-built ``MeshSimplifier/Chain`` for `geometry`, sharing
    /// its uploaded GPU buffers across all instances referencing `geometry`.
    ///
    /// - Throws: ``Failure`` if `chain.originalTriangleCount` does not match
    ///   the original mesh's triangle count or if Metal buffer upload fails.
    @MainActor public func setLODChain(_ chain: MeshSimplifier.Chain, for geometry: any TriangleGeometry) throws {
        let key = ObjectIdentifier(geometry)
        if meshes[key] == nil {
            let data = try geometry.triangleData()
            let textures = try decodeTextures(data.textures)
            let original = try uploadBuffers(data, textures: textures)
            meshes[key] = MeshEntry(geometry: geometry, original: original, textures: textures, lastUsedFrame: frameCounter)
        }
        guard let original = meshes[key]?.original else { return }
        guard chain.originalTriangleCount == original.triangleCount else {
            throw Failure("LOD chain triangle count (\(chain.originalTriangleCount)) does not match original mesh (\(original.triangleCount)).")
        }
        meshes[key]?.lodTask?.cancel()
        meshes[key]?.lodTask = nil
        try installLODChain(chain, forKey: key)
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

    @MainActor private func decodeTextures(_ payloads: [Data]) throws -> [DecodedTexture] {
        var decoded: [DecodedTexture] = []
        decoded.reserveCapacity(payloads.count)
        #if os(macOS)
        let storageMode: MTLStorageMode = device.hasUnifiedMemory ? .shared : .managed
        #else
        let storageMode: MTLStorageMode = .shared
        #endif
        for data in payloads {
            guard let source = CGImageSourceCreateWithData(data as CFData, nil),
                  let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
                throw Failure("Failed to decode PBR PNG texture.")
            }
            let width = cgImage.width
            let height = cgImage.height
            guard width > 0, height > 0, width <= 16_384, height <= 16_384 else {
                throw Failure("PBR texture dimensions out of supported range.")
            }
            let colorSpace = cgImage.colorSpace ?? CGColorSpaceCreateDeviceRGB()
            var format = vImage_CGImageFormat(
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                colorSpace: Unmanaged.passUnretained(colorSpace),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                version: 0,
                decode: nil,
                renderingIntent: .defaultIntent
            )
            var buffer = vImage_Buffer()
            let status = vImageBuffer_InitWithCGImage(&buffer, &format, nil, cgImage, vImage_Flags(kvImageNoFlags))
            guard status == kvImageNoError, let pixels = buffer.data else {
                if let ptr = buffer.data { free(ptr) }
                throw Failure("Failed to unpack straight RGBA8 pixels for PBR PNG texture.")
            }
            defer { free(pixels) }
            var minChannel = SIMD4<UInt8>(repeating: 255)
            var maxChannel = SIMD4<UInt8>(repeating: 0)
            let base = pixels.assumingMemoryBound(to: UInt8.self)
            let rowStride = buffer.rowBytes
            let widthBytes = width * 4
            for y in 0..<height {
                let row = base.advanced(by: y * rowStride)
                var x = 0
                while x < widthBytes {
                    let r = row[x]
                    let g = row[x + 1]
                    let b = row[x + 2]
                    let a = row[x + 3]
                    if r < minChannel.x { minChannel.x = r }
                    if g < minChannel.y { minChannel.y = g }
                    if b < minChannel.z { minChannel.z = b }
                    if a < minChannel.w { minChannel.w = a }
                    if r > maxChannel.x { maxChannel.x = r }
                    if g > maxChannel.y { maxChannel.y = g }
                    if b > maxChannel.z { maxChannel.z = b }
                    if a > maxChannel.w { maxChannel.w = a }
                    x += 4
                }
            }
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm,
                width: width,
                height: height,
                mipmapped: max(width, height) > 1
            )
            descriptor.storageMode = storageMode
            descriptor.usage = [.shaderRead, .pixelFormatView]
            guard let linear = device.makeTexture(descriptor: descriptor),
                  let srgb = linear.makeTextureView(pixelFormat: .rgba8Unorm_srgb) else {
                throw Failure("Insufficient memory for PBR GPU texture.")
            }
            linear.replace(
                region: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0,
                withBytes: pixels,
                bytesPerRow: buffer.rowBytes
            )
            decoded.append(DecodedTexture(
                linear: linear,
                srgb: srgb,
                minChannel: minChannel,
                maxChannel: maxChannel,
                needsMipmaps: linear.mipmapLevelCount > 1
            ))
        }
        return decoded
    }

    private static func makeMaterialUniform(
        material: TriangleMaterial,
        data: TriangleData,
        faceVaryingUVs: Bool,
        alphaModeOverride: UInt32? = nil
    ) -> PBRMaterialUniform {
        var mask: UInt32 = 0
        if data.colors != nil { mask |= 1 << 0 }
        if data.normals != nil { mask |= 1 << 1 }
        if faceVaryingUVs {
            mask |= 1 << 3
        } else if data.uvs != nil {
            mask |= 1 << 2
        }
        if data.opacity != nil { mask |= 1 << 4 }
        if data.metallic != nil { mask |= 1 << 5 }
        if data.roughness != nil { mask |= 1 << 6 }
        if data.occlusion != nil { mask |= 1 << 7 }
        if data.emissive != nil { mask |= 1 << 8 }
        if material.baseColorMap != nil { mask |= 1 << 9 }
        if material.metallicMap != nil { mask |= 1 << 10 }
        if material.roughnessMap != nil { mask |= 1 << 11 }
        if material.opacityMap != nil { mask |= 1 << 12 }
        if material.normalMap != nil { mask |= 1 << 13 }
        if material.occlusionMap != nil { mask |= 1 << 14 }
        if material.emissiveMap != nil { mask |= 1 << 15 }
        if material.baseColorFactor != nil { mask |= 1 << 16 }
        if material.opacityFactor != nil { mask |= 1 << 17 }
        if material.metallicFactor != nil { mask |= 1 << 18 }
        if material.roughnessFactor != nil { mask |= 1 << 19 }
        if material.emissiveFactor != nil { mask |= 1 << 20 }

        var channels: UInt32 = 0
        if let ch = material.metallicMap { channels |= ch.component.rawValue & 3 }
        if let ch = material.roughnessMap { channels |= (ch.component.rawValue & 3) << 2 }
        if let ch = material.opacityMap { channels |= (ch.component.rawValue & 3) << 4 }
        if let ch = material.occlusionMap { channels |= (ch.component.rawValue & 3) << 6 }

        let alphaMode: UInt32
        let cutoff: Float
        switch material.alphaMode {
        case .opaque:
            alphaMode = alphaModeOverride ?? 0; cutoff = 0
        case .mask(let c):
            alphaMode = alphaModeOverride ?? 1; cutoff = c
        case .blend:
            alphaMode = alphaModeOverride ?? 2; cutoff = 0
        }
        let base = material.baseColorFactor ?? SIMD3<Float>(repeating: 1)
        let emit = material.emissiveFactor ?? SIMD3<Float>(repeating: 1)
        return PBRMaterialUniform(
            baseColorOpacity: SIMD4(base, material.opacityFactor ?? 1),
            mrAoNormal: SIMD4(material.metallicFactor ?? 1, material.roughnessFactor ?? 1,
                              material.occlusionStrength, material.normalScale),
            emissiveCutoff: SIMD4(emit, cutoff),
            flags: SIMD4(mask, channels, alphaMode, 0)
        )
    }

    private static func makeSubmesh(
        materialIndex: Int,
        material: TriangleMaterial,
        indexOffset: Int,
        indexCount: Int,
        data: TriangleData,
        textures: [DecodedTexture],
        faceVaryingUVs: Bool,
        vertexOpacityRange: inout (Float, Float)?,
        vertexColorAlphaRange: inout (Float, Float)?
    ) -> Submesh {
        guard case .blend = material.alphaMode else {
            return Submesh(
                materialIndex: materialIndex,
                indexOffset: indexOffset,
                indexCount: indexCount,
                solidUniform: makeMaterialUniform(material: material, data: data, faceVaryingUVs: faceVaryingUVs),
                blendUniform: nil
            )
        }
        let factor = material.opacityFactor ?? 1
        let minAlpha: Float
        let maxAlpha: Float
        if let opMap = material.opacityMap, textures.indices.contains(opMap.texture) {
            let comp = Int(opMap.component.rawValue)
            minAlpha = Float(textures[opMap.texture].minChannel[comp]) / 255.0 * factor
            maxAlpha = Float(textures[opMap.texture].maxChannel[comp]) / 255.0 * factor
        } else if let opData = data.opacity {
            let range: (Float, Float)
            if let cached = vertexOpacityRange {
                range = cached
            } else {
                var lo: Float = .infinity
                var hi: Float = -.infinity
                opData.withUnsafeBytes { bytes in
                    var off = 0
                    while off < bytes.count {
                        let v = bytes.loadUnaligned(fromByteOffset: off, as: Float.self)
                        if v < lo { lo = v }
                        if v > hi { hi = v }
                        off += 4
                    }
                }
                range = lo <= hi ? (lo, hi) : (1, 1)
                vertexOpacityRange = range
            }
            minAlpha = range.0 * factor
            maxAlpha = range.1 * factor
        } else if let colData = data.colors {
            let range: (Float, Float)
            if let cached = vertexColorAlphaRange {
                range = cached
            } else {
                var lo: Float = .infinity
                var hi: Float = -.infinity
                colData.withUnsafeBytes { bytes in
                    var off = 12
                    while off < bytes.count {
                        let v = bytes.loadUnaligned(fromByteOffset: off, as: Float.self)
                        if v < lo { lo = v }
                        if v > hi { hi = v }
                        off += 16
                    }
                }
                range = lo <= hi ? (lo, hi) : (1, 1)
                vertexColorAlphaRange = range
            }
            minAlpha = range.0 * factor
            maxAlpha = range.1 * factor
        } else {
            minAlpha = factor
            maxAlpha = factor
        }

        if minAlpha >= pbrSolidAlpha {
            return Submesh(
                materialIndex: materialIndex,
                indexOffset: indexOffset,
                indexCount: indexCount,
                solidUniform: makeMaterialUniform(material: material, data: data, faceVaryingUVs: faceVaryingUVs, alphaModeOverride: 0),
                blendUniform: nil
            )
        } else if maxAlpha < pbrSolidAlpha {
            return Submesh(
                materialIndex: materialIndex,
                indexOffset: indexOffset,
                indexCount: indexCount,
                solidUniform: nil,
                blendUniform: makeMaterialUniform(material: material, data: data, faceVaryingUVs: faceVaryingUVs, alphaModeOverride: 2)
            )
        } else {
            return Submesh(
                materialIndex: materialIndex,
                indexOffset: indexOffset,
                indexCount: indexCount,
                solidUniform: makeMaterialUniform(material: material, data: data, faceVaryingUVs: faceVaryingUVs, alphaModeOverride: 3),
                blendUniform: makeMaterialUniform(material: material, data: data, faceVaryingUVs: faceVaryingUVs, alphaModeOverride: 2)
            )
        }
    }

    @MainActor private func uploadBuffers(_ data: TriangleData, textures: [DecodedTexture]) throws -> Buffers {
        func upload(_ bytes: Data) throws -> MTLBuffer {
            try bytes.withUnsafeBytes { raw in
                guard let address = raw.baseAddress, raw.count <= device.maxBufferLength,
                      let buffer = device.makeBuffer(bytes: address, length: raw.count, options: .storageModeShared)
                else { throw Failure("Insufficient memory for triangle buffers.") }
                return buffer
            }
        }
        let isPBR = data.isPBR
        let effectiveMaterials = isPBR ? (data.materials ?? [TriangleMaterial()]) : []
        let faceVaryingUVs: Bool
        let rawUVData: Data?
        switch data.uvs {
        case .vertex(let d):
            faceVaryingUVs = false; rawUVData = d
        case .faceVarying(let d):
            faceVaryingUVs = true; rawUVData = d
        case nil:
            faceVaryingUVs = false; rawUVData = nil
        }

        let finalIndicesData: Data
        let finalUVData: Data?
        var submeshes: [Submesh] = []
        var vertexOpacityRange: (Float, Float)? = nil
        var vertexColorAlphaRange: (Float, Float)? = nil
        if isPBR, let matIDs = data.materialIDs, effectiveMaterials.count > 1 {
            let triCount = data.triangleCount
            var buckets = Array(repeating: [Int](), count: effectiveMaterials.count)
            matIDs.withUnsafeBytes { mBytes in
                for f in 0..<triCount {
                    let mid = min(Int(mBytes.loadUnaligned(fromByteOffset: f * 4, as: UInt32.self)),
                                  effectiveMaterials.count - 1)
                    buckets[mid].append(f)
                }
            }
            var reorderedIndices = Data(count: data.indices.count)
            var reorderedCornerUVs: Data? = faceVaryingUVs ? Data(count: triCount * 24) : nil
            var outTri = 0
            data.indices.withUnsafeBytes { srcIdx in
                reorderedIndices.withUnsafeMutableBytes { dstIdx in
                    for (mid, tris) in buckets.enumerated() where !tris.isEmpty {
                        let startCorner = outTri * 3
                        let material = effectiveMaterials[mid]
                        submeshes.append(Self.makeSubmesh(
                            materialIndex: mid,
                            material: material,
                            indexOffset: startCorner,
                            indexCount: tris.count * 3,
                            data: data,
                            textures: textures,
                            faceVaryingUVs: faceVaryingUVs,
                            vertexOpacityRange: &vertexOpacityRange,
                            vertexColorAlphaRange: &vertexColorAlphaRange
                        ))
                        for f in tris {
                            memcpy(dstIdx.baseAddress!.advanced(by: outTri * 12),
                                   srcIdx.baseAddress!.advanced(by: f * 12), 12)
                            outTri += 1
                        }
                    }
                }
            }
            if faceVaryingUVs, let rawUVData {
                var uvCursor = 0
                rawUVData.withUnsafeBytes { srcUV in
                    reorderedCornerUVs!.withUnsafeMutableBytes { dstUV in
                        for tris in buckets where !tris.isEmpty {
                            for f in tris {
                                memcpy(dstUV.baseAddress!.advanced(by: uvCursor * 24),
                                       srcUV.baseAddress!.advanced(by: f * 24), 24)
                                uvCursor += 1
                            }
                        }
                    }
                }
            }
            finalIndicesData = reorderedIndices
            finalUVData = faceVaryingUVs ? reorderedCornerUVs : rawUVData
        } else {
            finalIndicesData = data.indices
            finalUVData = rawUVData
            if isPBR {
                submeshes.append(Self.makeSubmesh(
                    materialIndex: 0,
                    material: effectiveMaterials[0],
                    indexOffset: 0,
                    indexCount: data.triangleCount * 3,
                    data: data,
                    textures: textures,
                    faceVaryingUVs: faceVaryingUVs,
                    vertexOpacityRange: &vertexOpacityRange,
                    vertexColorAlphaRange: &vertexColorAlphaRange
                ))
            }
        }

        let vertices = try upload(data.positions)
        let indices = try upload(finalIndicesData)
        let colors = try data.colors.map(upload)
        let normals = try data.normals.map(upload)
        let uvs = isPBR ? try finalUVData.map(upload) : nil
        let emissive = isPBR ? try data.emissive.map(upload) : nil
        let pbrScalars: MTLBuffer?
        if isPBR, data.metallic != nil || data.roughness != nil || data.opacity != nil || data.occlusion != nil {
            let vCount = data.vertexCount
            let (scalarBytes, overflow) = vCount.multipliedReportingOverflow(by: 4 * MemoryLayout<Float16>.stride)
            guard !overflow, scalarBytes > 0, scalarBytes <= device.maxBufferLength,
                  let buffer = device.makeBuffer(length: scalarBytes, options: .storageModeShared) else {
                throw Failure("Insufficient memory for PBR scalar buffer.")
            }
            let out = buffer.contents().assumingMemoryBound(to: Float16.self)
            for i in 0..<vCount {
                out[i * 4 + 0] = Float16(0)
                out[i * 4 + 1] = Float16(1)
                out[i * 4 + 2] = Float16(1)
                out[i * 4 + 3] = Float16(1)
            }
            func writeChannel(_ channel: Data?, lane: Int) {
                guard let channel else { return }
                channel.withUnsafeBytes { bytes in
                    for i in 0..<vCount {
                        out[i * 4 + lane] = Float16(bytes.loadUnaligned(fromByteOffset: i * 4, as: Float.self))
                    }
                }
            }
            writeChannel(data.metallic, lane: 0)
            writeChannel(data.roughness, lane: 1)
            writeChannel(data.opacity, lane: 2)
            writeChannel(data.occlusion, lane: 3)
            pbrScalars = buffer
        } else {
            pbrScalars = nil
        }
        let byteSize = vertices.length + indices.length
            + (colors?.length ?? 0) + (normals?.length ?? 0)
            + (uvs?.length ?? 0) + (pbrScalars?.length ?? 0) + (emissive?.length ?? 0)
        return Buffers(
            vertices: vertices,
            indices: indices,
            colors: colors,
            normals: normals,
            uvs: uvs,
            pbrScalars: pbrScalars,
            emissive: emissive,
            isPBR: isPBR,
            faceVaryingUVs: faceVaryingUVs,
            materials: effectiveMaterials,
            submeshes: submeshes,
            count: data.indices.count / 4,
            triangleCount: data.triangleCount,
            byteSize: byteSize
        )
    }

    @MainActor private func installLODChain(_ chain: MeshSimplifier.Chain, forKey key: ObjectIdentifier) throws {
        guard var entry = meshes[key] else { return }
        var uploaded: [(geometricError: Float, buffers: Buffers)] = []
        uploaded.reserveCapacity(chain.levels.count)
        for level in chain.levels {
            let gpuBuffers = try uploadBuffers(level.data, textures: entry.textures)
            uploaded.append((level.geometricError, gpuBuffers))
        }
        entry.lods = uploaded
        entry.lodBuilt = true
        entry.lodTask = nil
        meshes[key] = entry
        evictLODCacheIfNeeded(preserving: key)
        layers = nil
    }

    @MainActor private func evictLODCacheIfNeeded(preserving activeKey: ObjectIdentifier?) {
        let budget = lodPolicy.maxCacheBytes
        while cachedMeshLODBytes > budget {
            let victimKey = meshes
                .filter { $0.key != activeKey && !$0.value.lods.isEmpty }
                .min { $0.value.lastUsedFrame < $1.value.lastUsedFrame }?
                .key
            if let victimKey {
                meshes[victimKey]?.lods.removeAll()
                meshes[victimKey]?.lodBuilt = false
                meshes[victimKey]?.lodTask?.cancel()
                meshes[victimKey]?.lodTask = nil
                continue
            }
            if let activeKey, var active = meshes[activeKey], !active.lods.isEmpty {
                // Drop finest/largest simplified levels first so compact distant
                // levels remain available inside tight budgets without rebuild thrash.
                active.lods.removeFirst()
                meshes[activeKey] = active
                continue
            }
            break
        }
    }

    @MainActor private func scheduleLODBuildIfNeeded(forKey key: ObjectIdentifier, sourceData: TriangleData) {
        guard lodPolicy.enabled,
              var entry = meshes[key],
              !entry.lodBuilt,
              entry.lodTask == nil,
              entry.original.triangleCount >= lodPolicy.minimumTrianglesForLOD else {
            return
        }
        let policy = lodPolicy
        let generation = lodGeneration
        let task = Task { [weak self] in
            do {
                let chain = try await MeshSimplifier.buildLODChain(for: sourceData, policy: policy)
                guard let self, !Task.isCancelled,
                      self.lodGeneration == generation,
                      self.lodPolicy == policy,
                      self.meshes[key] != nil else { return }
                self.meshes[key]?.lodTask = nil
                do {
                    try self.installLODChain(chain, forKey: key)
                    self.onMeshLODReady?()
                } catch {
                    self.meshes[key]?.lodBuilt = true
                }
            } catch is CancellationError {
                guard let self, self.lodGeneration == generation else { return }
                self.meshes[key]?.lodTask = nil
            } catch {
                guard let self, self.lodGeneration == generation else { return }
                self.meshes[key]?.lodTask = nil
                self.meshes[key]?.lodBuilt = true
            }
        }
        entry.lodTask = task
        meshes[key] = entry
    }

    @MainActor private func ensureEntry(_ geometry: any TriangleGeometry,
                                        interactive: Bool) throws -> (entry: MeshEntry, fetchedData: TriangleData?) {
        let key = ObjectIdentifier(geometry)
        if var existing = meshes[key] {
            if interactive {
                existing.lastUsedFrame = frameCounter
                meshes[key] = existing
                if lodPolicy.enabled && !existing.lodBuilt && existing.lodTask == nil
                    && existing.original.triangleCount >= lodPolicy.minimumTrianglesForLOD {
                    let data = try existing.geometry.triangleData()
                    return (existing, data)
                }
            }
            return (existing, nil)
        }
        let data = try geometry.triangleData()
        let textures = try decodeTextures(data.textures)
        let original = try uploadBuffers(data, textures: textures)
        let entry = MeshEntry(geometry: geometry, original: original, textures: textures, lastUsedFrame: frameCounter)
        if interactive {
            meshes[key] = entry
        }
        return (entry, data)
    }

    @MainActor private func selectLOD(
        for mesh: Mesh,
        entry: MeshEntry,
        camera: [SIMD4<Float>],
        interactive: Bool
    ) -> (level: Int, buffers: Buffers) {
        guard interactive, lodPolicy.enabled, !entry.lods.isEmpty else {
            return (0, entry.original)
        }
        let center = (mesh.low + mesh.high) * 0.5
        let radius = max(simd_length(mesh.high - mesh.low) * 0.5, 1e-4)
        let camCenter = SIMD3(camera[3].x, camera[3].y, camera[3].z)
        let sceneRadius = max(camera[3].w, 0.01)
        let camBack = SIMD3(camera[2].x, camera[2].y, camera[2].z)
        let camDist = camera[2].w
        let focal = camera[4].z
        let worldScale = max(
            simd_length(SIMD3(mesh.model.columns.0.x, mesh.model.columns.0.y, mesh.model.columns.0.z)),
            max(
                simd_length(SIMD3(mesh.model.columns.1.x, mesh.model.columns.1.y, mesh.model.columns.1.z)),
                simd_length(SIMD3(mesh.model.columns.2.x, mesh.model.columns.2.y, mesh.model.columns.2.z))
            ),
            1e-6
        )
        let depth = max(camDist - simd_dot(center - camCenter, camBack) - radius, 0.001 * sceneRadius)
        let prev = instanceLODLevels[mesh.id] ?? 0
        let h = lodPolicy.hysteresis
        let coarserLimit = lodPolicy.maxScreenErrorPixels * (1 - h)
        let keepOrFinerLimit = lodPolicy.maxScreenErrorPixels * (1 + h)

        var chosenLevel = 0
        for idx in stride(from: entry.lods.count, through: 1, by: -1) {
            let err = entry.lods[idx - 1].geometricError
            let projectedErrorPx = (err * worldScale / depth) * focal
            let threshold = (idx > prev) ? coarserLimit : keepOrFinerLimit
            if projectedErrorPx <= threshold {
                chosenLevel = idx
                break
            }
        }
        let buffers = chosenLevel == 0 ? entry.original : entry.lods[chosenLevel - 1].buffers
        instanceLODLevels[mesh.id] = chosenLevel
        lastSelectedMeshLODs[mesh.id] = (chosenLevel, buffers.triangleCount)
        return (chosenLevel, buffers)
    }

    // The display commits in order on the main actor. Offscreen captures never
    // publish textures into this cache or displace the interactive camera.
    @MainActor private var layers: (camera: [SIMD4<Float>], scene: [Mesh], transforms: [GaussianTransform], optimized: Bool, selectedLODs: [Int], city: MTLTexture, reflection: MTLTexture)?
    // A single ordered queue and tracked Metal resources protect earlier reads
    // from later clears, including when multiple frames are in flight.
    @MainActor private var depthTargets: [MTLTexture?] = [nil, nil]

    @MainActor var viewportTextureIDs: [ObjectIdentifier] {
        let colors = [layers?.city, layers?.reflection]
        return (colors + depthTargets).compactMap { $0.map { ObjectIdentifier($0) } }
    }

    // Per-view (foreground / reflection) stationary-projection reuse state,
    // allocated lazily and only used when `interactive && animated`.
    @MainActor private var projectedSecondary: MTLBuffer?
    @MainActor private var sortKeysSecondary: MTLBuffer?
    @MainActor private var shadowCoverage: MTLBuffer?
    @MainActor private var compactOrder: MTLBuffer?
    @MainActor private var occCoverage: MTLBuffer?
    @MainActor private var tileRaw: MTLBuffer?
    @MainActor private var tileSafe: MTLBuffer?
    @MainActor private var occMeta: MTLBuffer?
    @MainActor private var staticBinsBuffers: [MTLBuffer?] = [nil, nil]
    @MainActor private var projectionStates: [ProjectionState] = [ProjectionState(), ProjectionState()]
    // Water reflection texture reused for 2 of every 3 animated frames when
    // camera, scene topology, and framing are unchanged (transform-only
    // changes are allowed; the reflection lags them by at most 2 frames).
    private struct ReflectionReuse {
        var keyCamera: [SIMD4<Float>]
        var scene: [Mesh]
        var ranges: [Range<Int>]
        var texture: MTLTexture
        var age: Int
    }
    @MainActor private var reflectionReuse: ReflectionReuse?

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
    ///   - transforms: Per-range similarity transforms applied to the Gaussian
    ///     cloud on the GPU. When non-empty, the ranges must partition
    ///     `0..<count` in order without gaps, overlaps, or empty ranges, each
    ///     translation must be finite, each `wxyz` rotation must be unit
    ///     length (`|‖q‖² - 1| <= 1e-2`), and each scale must be finite and
    ///     strictly positive. Camera framing, scene bounds, and the water
    ///     plane are computed from the untransformed cloud and do not change
    ///     with `transforms`. Defaults to empty (static cloud).
    ///   - framingBounds: Optional `(minimum, maximum)` world bounds used for
    ///     camera framing and the water plane instead of the cloud and scene
    ///     bounds. Must be finite with `minimum <= maximum` componentwise.
    ///     Supply the world bounds of base placements (excluding animation)
    ///     so framing stays fixed while transforms move. Defaults to `nil`.
    ///   - animated: Enables animated-playback optimizations, but only when
    ///     `interactive` is also `true`: stationary-range projection reuse,
    ///     quarter-resolution reflection/shadow layers, and distance-based
    ///     splat LOD. Captures and static frames keep full quality.
    ///     Defaults to `false`.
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
               scene: [Mesh] = [], background: MTLClearColor = MTLClearColorMake(0, 0, 0, 1),
               transforms: [GaussianTransform] = [],
               framingBounds: (SIMD3<Float>, SIMD3<Float>)? = nil,
               animated: Bool = false) throws -> MTLCommandBuffer {
        guard texture.device === device, texture.pixelFormat == .bgra8Unorm,
              texture.textureType == .type2D, zoom.isFinite, zoom > 0 else {
            throw Failure("Expected a BGRA8Unorm 2D target on the renderer device and positive zoom.")
        }
        if !transforms.isEmpty {
            var expectedLowerBound = 0
            for transform in transforms {
                let rotation = transform.rotation
                let normSquared = rotation.x * rotation.x + rotation.y * rotation.y
                    + rotation.z * rotation.z + rotation.w * rotation.w
                guard transform.range.lowerBound == expectedLowerBound, !transform.range.isEmpty,
                      [transform.translation.x, transform.translation.y, transform.translation.z,
                       rotation.x, rotation.y, rotation.z, rotation.w].allSatisfy(\.isFinite),
                      normSquared.isFinite, abs(normSquared - 1) <= 1e-2,
                      transform.scale.isFinite, transform.scale > 0 else {
                    throw Failure("Transforms must partition 0..<count in order with finite translations, unit wxyz rotations, and positive scales.")
                }
                expectedLowerBound = transform.range.upperBound
            }
            guard expectedLowerBound == count else {
                throw Failure("Transforms must partition 0..<count in order with finite translations, unit wxyz rotations, and positive scales.")
            }
        }
        if let framingBounds {
            let (low, high) = framingBounds
            guard [low.x, low.y, low.z, high.x, high.y, high.z].allSatisfy(\.isFinite),
                  low.x <= high.x, low.y <= high.y, low.z <= high.z else {
                throw Failure("framingBounds must be finite with minimum <= maximum componentwise.")
            }
        }
        let failure = Failure("Could not encode the frame.")
        guard let cmd = queue.makeCommandBuffer() else { throw failure }
        let (minimum, maximum) = framingBounds ?? bounds(scene)
        let optimized = interactive && animated
        let center = (minimum + maximum) * 0.5
        let radius = max(simd_length(maximum - minimum) * 0.5, 0.01)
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
        if interactive {
            frameCounter &+= 1
            let keys = Set(scene.map { ObjectIdentifier($0.geometry) })
            for (key, entry) in meshes where !keys.contains(key) {
                entry.lodTask?.cancel()
            }
            meshes = meshes.filter { keys.contains($0.key) }
            let liveIDs = Set(scene.map(\.id))
            instanceLODLevels = instanceLODLevels.filter { liveIDs.contains($0.key) }
            lastSelectedMeshLODs = lastSelectedMeshLODs.filter { liveIDs.contains($0.key) }
        }
        var draws: [(key: ObjectIdentifier, model: simd_float4x4, worldCenter: SIMD3<Float>, buffers: Buffers, textures: [DecodedTexture])] = []
        draws.reserveCapacity(scene.count)
        var selectedLODs: [Int] = []
        selectedLODs.reserveCapacity(scene.count)
        var scheduledKeys = Set<ObjectIdentifier>()
        var pendingMipEntries: [ObjectIdentifier: [DecodedTexture]] = [:]
        var ephemeralTextures: [DecodedTexture] = []
        for mesh in scene {
            let key = ObjectIdentifier(mesh.geometry)
            let (entry, fetchedData) = try ensureEntry(mesh.geometry, interactive: interactive)
            if interactive, let fetchedData, scheduledKeys.insert(key).inserted {
                scheduleLODBuildIfNeeded(forKey: key, sourceData: fetchedData)
            }
            let chosen = selectLOD(for: mesh, entry: entry, camera: camera, interactive: interactive)
            let worldCenter = (mesh.low + mesh.high) * 0.5
            draws.append((key, mesh.model, worldCenter, chosen.buffers, entry.textures))
            if entry.textures.contains(where: \.needsMipmaps) {
                if interactive {
                    pendingMipEntries[key] = entry.textures
                } else {
                    ephemeralTextures.append(contentsOf: entry.textures.filter(\.needsMipmaps))
                }
            }
            selectedLODs.append(chosen.level)
        }
        // Generate mipmaps once on the active command buffer before any draw samples them.
        if !pendingMipEntries.isEmpty || !ephemeralTextures.isEmpty {
            guard let mipBlit = cmd.makeBlitCommandEncoder() else { throw failure }
            for (key, textures) in pendingMipEntries {
                for i in textures.indices where textures[i].needsMipmaps {
                    mipBlit.generateMipmaps(for: textures[i].linear)
                    meshes[key]?.textures[i].needsMipmaps = false
                }
            }
            for tex in ephemeralTextures where tex.needsMipmaps {
                mipBlit.generateMipmaps(for: tex.linear)
            }
            mipBlit.endEncoding()
        }
        // Storage lifetime is independent of cached pixel validity. Each pass
        // clears its target before redrawing. Captures always use fresh targets.
        func targetTexture(width: Int, height: Int, depth: Bool, previous: MTLTexture?) throws -> MTLTexture {
            if interactive, let previous, previous.width == width, previous.height == height {
                return previous
            }
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: depth ? .depth32Float : .bgra8Unorm, width: width, height: height, mipmapped: false)
            descriptor.storageMode = .private
            descriptor.usage = depth ? .renderTarget : [.renderTarget, .shaderRead]
            guard let result = device.makeTexture(descriptor: descriptor) else { throw failure }
            return result
        }
        if interactive && draws.isEmpty { depthTargets = [nil, nil] }

        func drawScene(into target: MTLTexture, clearColor: MTLClearColor, slot: Int = 0, optimized: Bool = false) throws {
            // Black ground shadows accumulate alpha as 1 - product(1 - alpha).
            // Water and foreground color still require global depth ordering.
            let compactShadow = optimized && slot == 1 && surface != .water
            let useOcclusion = optimized && !compactShadow && slot == 0 && count > 0 && count <= 65536 * 1024
            let activeProjected: MTLBuffer
            let activeSortKeys: MTLBuffer
            if optimized && slot == 1 && count > 0 {
                let bytes = compactShadow ? count * 24 : projected.length
                if let projectedSecondary, projectedSecondary.length >= bytes {
                    activeProjected = projectedSecondary
                } else {
                    guard let buffer = device.makeBuffer(length: bytes,
                                                         options: .storageModePrivate) else { throw failure }
                    projectedSecondary = buffer
                    activeProjected = buffer
                }
                if compactShadow {
                    activeSortKeys = sortKeys // unused in compactShadow
                } else if let sortKeysSecondary {
                    activeSortKeys = sortKeysSecondary
                } else {
                    guard let buffer = device.makeBuffer(length: sortKeys.length,
                                                         options: .storageModePrivate) else { throw failure }
                    sortKeysSecondary = buffer
                    activeSortKeys = buffer
                }
            } else {
                activeProjected = projected
                activeSortKeys = sortKeys
            }
            if count > 0 {
                let activeShadowOcc: MTLBuffer
                let covBytes = target.width * target.height * 4
                if compactShadow {
                    guard covBytes > 0, covBytes <= device.maxBufferLength else { throw failure }
                    if let shadowCoverage, shadowCoverage.length >= covBytes {
                        activeShadowOcc = shadowCoverage
                    } else {
                        guard let buffer = device.makeBuffer(length: covBytes,
                                                             options: .storageModePrivate) else { throw failure }
                        shadowCoverage = buffer
                        activeShadowOcc = buffer
                    }
                } else {
                    activeShadowOcc = activeSortKeys
                }
                guard let clear = cmd.makeBlitCommandEncoder() else { throw failure }
                if compactShadow {
                    // The main scan already set vertexCount=4 and both starts=0.
                    clear.fill(buffer: arguments, range: 4..<8, value: 0)
                    clear.fill(buffer: activeShadowOcc, range: 0..<covBytes, value: 0)
                } else {
                    clear.fill(buffer: bins, range: 0..<bins.length, value: 0)
                }
                clear.endEncoding()
                // Ranges share a histogram for color or a compact draw for shadows.
                let ranges = transforms.isEmpty
                    ? [GaussianTransform(range: 0..<count)] : transforms
                func dispatchBatch(_ batch: [GaussianTransform]) throws {
                    guard !batch.isEmpty else { return }
                    guard let encoder = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)
                        ?? cmd.makeComputeCommandEncoder() else { throw failure }
                    encoder.setComputePipelineState(compactShadow ? projectShadow : project)
                    for (index, buffer) in (inputs + [activeProjected, compactShadow ? arguments : bins]).enumerated() {
                        encoder.setBuffer(buffer, offset: 0, index: index)
                    }
                    camera.withUnsafeBytes { raw in
                        encoder.setBytes(raw.baseAddress!, length: raw.count, index: 7)
                    }
                    encoder.setBuffer(compactShadow ? activeShadowOcc : activeSortKeys, offset: 0, index: 10)
                    let lod = optimized && slot == 1 ? SIMD4<Float>(0.85, 0.8, 0, 0) : .zero
                    for transform in batch {
                        var uniform = TransformUniform(
                            translationScale: SIMD4(transform.translation, transform.scale),
                            rotation: transform.rotation,
                            // Coverage-preserving LOD on the secondary quarter-res
                            // reflection/shadow view only (slot 1): 0.85 px /
                            // opacity 0.8. Foreground (slot 0) keeps all splats
                            // during animation so dense sub-pixel FLiTo armor
                            // surfaces never erode or flicker.
                            lod: lod)
                        withUnsafeBytes(of: &uniform) { raw in
                            encoder.setBytes(raw.baseAddress!, length: raw.count, index: 8)
                        }
                        var baseOffset = UInt32(transform.range.lowerBound)
                        withUnsafeBytes(of: &baseOffset) { raw in
                            encoder.setBytes(raw.baseAddress!, length: raw.count, index: 9)
                        }
                        encoder.dispatchThreads(
                            MTLSize(width: transform.range.count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                    encoder.endEncoding()
                }
                func copyBins(from source: MTLBuffer, to destination: MTLBuffer) throws {
                    guard let blit = cmd.makeBlitCommandEncoder() else { throw failure }
                    blit.copy(from: source, sourceOffset: 0, to: destination,
                              destinationOffset: 0, size: bins.length)
                    blit.endEncoding()
                }
                if optimized && !compactShadow {
                    // Stationary-range reuse: ranges whose transform and the
                    // camera are unchanged keep their projected data and bin
                    // histogram from the previous frame of this view. Changed
                    // ranges re-project, then one global scan/sort/draw runs
                    // over all ranges, preserving global depth interleaving.
                    var state = projectionStates[slot]
                    // Both lists partition 0..<count in ascending range
                    // order, so unchanged ranges merge in linear time.
                    var unchanged: [GaussianTransform] = []
                    var previousIndex = 0
                    for candidate in ranges {
                        while previousIndex < state.transforms.count
                                && state.transforms[previousIndex].range.lowerBound < candidate.range.lowerBound {
                            previousIndex += 1
                        }
                        if previousIndex < state.transforms.count,
                           state.transforms[previousIndex] == candidate {
                            unchanged.append(candidate)
                        }
                    }
                    let unchangedRanges = Set(unchanged.map(\.range))
                    let hit = state.hasSnapshot && state.camera == camera
                        && state.snapshotRanges == unchanged.map(\.range) && !unchanged.isEmpty
                    let staticBins: MTLBuffer
                    if let cached = staticBinsBuffers[slot] {
                        staticBins = cached
                    } else {
                        guard let buffer = device.makeBuffer(length: bins.length,
                                                             options: .storageModePrivate) else { throw failure }
                        staticBinsBuffers[slot] = buffer
                        staticBins = buffer
                    }
                    if hit {
                        try copyBins(from: staticBins, to: bins)
                    } else {
                        try dispatchBatch(unchanged)
                        if !unchanged.isEmpty { try copyBins(from: bins, to: staticBins) }
                        state.snapshotRanges = unchanged.map(\.range)
                        state.hasSnapshot = !unchanged.isEmpty
                    }
                    try dispatchBatch(ranges.filter { !unchangedRanges.contains($0.range) })
                    state.camera = camera
                    state.transforms = ranges
                    projectionStates[slot] = state
                } else {
                    // Captures overwrite the foreground scratch. Compact shadows
                    // overwrite water scratch. Neither can reuse the old histogram.
                    projectionStates[slot] = ProjectionState()
                    try dispatchBatch(ranges)
                }
                if !compactShadow {
                    guard let encoder = cmd.makeComputeCommandEncoder() else { throw failure }
                    encoder.setComputePipelineState(scan)
                    encoder.setBuffer(bins, offset: 0, index: 0)
                    encoder.setBuffer(arguments, offset: 0, index: 1)
                    encoder.dispatchThreads(MTLSize(width: 256, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    encoder.setComputePipelineState(sort)
                    encoder.setBuffer(activeSortKeys, offset: 0, index: 0)
                    encoder.setBuffer(bins, offset: 0, index: 1)
                    encoder.setBuffer(order, offset: 0, index: 2)
                    encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    encoder.endEncoding()
                }
                if useOcclusion {
                    let orderBytes = count * 4
                    let occBytes = target.width * target.height * 4
                    guard occBytes > 0, occBytes <= device.maxBufferLength else { throw failure }
                    let activeCompactOrder: MTLBuffer
                    if let compactOrder, compactOrder.length >= orderBytes {
                        activeCompactOrder = compactOrder
                    } else {
                        guard let buffer = device.makeBuffer(length: orderBytes,
                                                             options: .storageModePrivate) else { throw failure }
                        compactOrder = buffer
                        activeCompactOrder = buffer
                    }
                    let activeOccCoverage: MTLBuffer
                    if let occCoverage, occCoverage.length >= occBytes {
                        activeOccCoverage = occCoverage
                    } else {
                        guard let buffer = device.makeBuffer(length: occBytes,
                                                             options: .storageModePrivate) else { throw failure }
                        occCoverage = buffer
                        activeOccCoverage = buffer
                    }
                    let tileWidth = (target.width + 1) / 2
                    let tileHeight = (target.height + 1) / 2
                    let tileBytes = tileWidth * tileHeight
                    guard tileBytes > 0, tileBytes <= device.maxBufferLength else { throw failure }
                    let activeTileRaw: MTLBuffer
                    if let tileRaw, tileRaw.length >= tileBytes {
                        activeTileRaw = tileRaw
                    } else {
                        guard let buffer = device.makeBuffer(length: tileBytes,
                                                             options: .storageModePrivate) else { throw failure }
                        tileRaw = buffer
                        activeTileRaw = buffer
                    }
                    let activeTileSafe: MTLBuffer
                    if let tileSafe, tileSafe.length >= tileBytes {
                        activeTileSafe = tileSafe
                    } else {
                        guard let buffer = device.makeBuffer(length: tileBytes,
                                                             options: .storageModePrivate) else { throw failure }
                        tileSafe = buffer
                        activeTileSafe = buffer
                    }
                    let activeOccMeta: MTLBuffer
                    if let occMeta {
                        activeOccMeta = occMeta
                    } else {
                        guard let buffer = device.makeBuffer(length: 512,
                                                             options: .storageModePrivate) else { throw failure }
                        occMeta = buffer
                        activeOccMeta = buffer
                    }
                    guard let clear = cmd.makeBlitCommandEncoder() else { throw failure }
                    clear.fill(buffer: activeOccCoverage, range: 0..<occBytes, value: 0)
                    clear.endEncoding()
                    guard let encoder = cmd.makeComputeCommandEncoder() else { throw failure }
                    encoder.setComputePipelineState(prepareOcc)
                    encoder.setBuffer(arguments, offset: 0, index: 0)
                    encoder.setBuffer(activeOccMeta, offset: 0, index: 1)
                    encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                    let tileGrid = MTLSize(width: tileWidth, height: tileHeight, depth: 1)
                    let tileGroup = MTLSize(width: 16, height: 16, depth: 1)
                    for slice in 0..<8 {
                        var sliceIndex = UInt32(slice)
                        if slice > 0 {
                            encoder.setComputePipelineState(cullOccSlice)
                            encoder.setBuffer(activeProjected, offset: 0, index: 0)
                            encoder.setBuffer(order, offset: 0, index: 1)
                            encoder.setBuffer(activeTileSafe, offset: 0, index: 2)
                            camera.withUnsafeBytes { raw in
                                encoder.setBytes(raw.baseAddress!, length: raw.count, index: 3)
                            }
                            encoder.setBuffer(activeOccMeta, offset: 0, index: 4)
                            withUnsafeBytes(of: &sliceIndex) { raw in
                                encoder.setBytes(raw.baseAddress!, length: raw.count, index: 5)
                            }
                            encoder.dispatchThreadgroups(
                                indirectBuffer: activeOccMeta,
                                indirectBufferOffset: slice * 16,
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                        }
                        if slice < 7 {
                            encoder.setComputePipelineState(accumOccSlice)
                            encoder.setBuffer(activeProjected, offset: 0, index: 0)
                            encoder.setBuffer(order, offset: 0, index: 1)
                            encoder.setBuffer(activeOccCoverage, offset: 0, index: 2)
                            camera.withUnsafeBytes { raw in
                                encoder.setBytes(raw.baseAddress!, length: raw.count, index: 3)
                            }
                            encoder.setBuffer(activeOccMeta, offset: 0, index: 4)
                            withUnsafeBytes(of: &sliceIndex) { raw in
                                encoder.setBytes(raw.baseAddress!, length: raw.count, index: 5)
                            }
                            encoder.dispatchThreadgroups(
                                indirectBuffer: activeOccMeta,
                                indirectBufferOffset: slice * 16,
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                            encoder.setComputePipelineState(buildTileRaw)
                            encoder.setBuffer(activeOccCoverage, offset: 0, index: 0)
                            encoder.setBuffer(activeTileRaw, offset: 0, index: 1)
                            camera.withUnsafeBytes { raw in
                                encoder.setBytes(raw.baseAddress!, length: raw.count, index: 2)
                            }
                            encoder.dispatchThreads(tileGrid, threadsPerThreadgroup: tileGroup)
                            encoder.setComputePipelineState(buildTileSafe)
                            encoder.setBuffer(activeTileRaw, offset: 0, index: 0)
                            encoder.setBuffer(activeTileSafe, offset: 0, index: 1)
                            camera.withUnsafeBytes { raw in
                                encoder.setBytes(raw.baseAddress!, length: raw.count, index: 2)
                            }
                            encoder.dispatchThreads(tileGrid, threadsPerThreadgroup: tileGroup)
                        }
                    }
                    encoder.setComputePipelineState(countAlive)
                    encoder.setBuffer(order, offset: 0, index: 0)
                    encoder.setBuffer(bins, offset: 0, index: 1)
                    encoder.setBuffer(activeOccMeta, offset: 0, index: 2)
                    encoder.dispatchThreadgroups(
                        indirectBuffer: activeOccMeta,
                        indirectBufferOffset: 96 * 4,
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    encoder.setComputePipelineState(scanAlive)
                    encoder.setBuffer(bins, offset: 0, index: 0)
                    encoder.setBuffer(arguments, offset: 0, index: 1)
                    encoder.setBuffer(activeOccMeta, offset: 0, index: 2)
                    encoder.dispatchThreads(MTLSize(width: 256, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    encoder.setComputePipelineState(compactAlive)
                    encoder.setBuffer(order, offset: 0, index: 0)
                    encoder.setBuffer(bins, offset: 0, index: 1)
                    encoder.setBuffer(activeCompactOrder, offset: 0, index: 2)
                    encoder.setBuffer(activeOccMeta, offset: 0, index: 3)
                    encoder.dispatchThreadgroups(
                        indirectBuffer: activeOccMeta,
                        indirectBufferOffset: 96 * 4,
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    encoder.endEncoding()
                }
            }
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].clearColor = clearColor
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            if !draws.isEmpty {
                let depth = try targetTexture(width: target.width, height: target.height,
                                              depth: true, previous: depthTargets[slot])
                if interactive { depthTargets[slot] = depth }
                pass.depthAttachment.texture = depth
                pass.depthAttachment.clearDepth = 0
                pass.depthAttachment.loadAction = .clear
                pass.depthAttachment.storeAction = .dontCare
            }
            guard let encoder = cmd.makeRenderCommandEncoder(descriptor: pass) else { throw failure }
            defer { encoder.endEncoding() }
            func encodePBRSubmesh(
                model initialModel: simd_float4x4,
                data: Buffers,
                textures: [DecodedTexture],
                submesh: Submesh,
                uniform initialUniform: PBRMaterialUniform
            ) {
                var model = initialModel
                var uniform = initialUniform
                let mat = data.materials[submesh.materialIndex]
                func tex(_ index: Int?, srgb: Bool) -> MTLTexture {
                    guard let index, textures.indices.contains(index) else {
                        return srgb ? fallbackWhiteSRGB : fallbackWhite
                    }
                    return srgb ? textures[index].srgb : textures[index].linear
                }
                let normalTex: MTLTexture = {
                    guard let index = mat.normalMap, textures.indices.contains(index) else {
                        return fallbackNormal
                    }
                    return textures[index].linear
                }()
                encoder.setVertexBuffer(data.vertices, offset: 0, index: 0)
                encoder.setVertexBuffer(data.colors ?? data.vertices, offset: 0, index: 1)
                encoder.setVertexBytes(&model, length: 64, index: 2)
                encoder.setVertexBytes(&uniform, length: MemoryLayout<PBRMaterialUniform>.stride, index: 4)
                encoder.setVertexBuffer(data.normals ?? data.vertices, offset: 0, index: 5)
                encoder.setVertexBuffer(data.uvs ?? data.vertices, offset: 0, index: 6)
                encoder.setVertexBuffer(data.pbrScalars ?? data.vertices, offset: 0, index: 7)
                encoder.setVertexBuffer(data.emissive ?? data.vertices, offset: 0, index: 8)
                encoder.setVertexBuffer(data.indices, offset: 0, index: 9)
                encoder.setFragmentBytes(&uniform, length: MemoryLayout<PBRMaterialUniform>.stride, index: 1)
                encoder.setFragmentTexture(tex(mat.baseColorMap, srgb: true), index: 0)
                encoder.setFragmentTexture(tex(mat.metallicMap?.texture, srgb: false), index: 1)
                encoder.setFragmentTexture(tex(mat.roughnessMap?.texture, srgb: false), index: 2)
                encoder.setFragmentTexture(tex(mat.opacityMap?.texture, srgb: false), index: 3)
                encoder.setFragmentTexture(normalTex, index: 4)
                encoder.setFragmentTexture(tex(mat.occlusionMap?.texture, srgb: false), index: 5)
                encoder.setFragmentTexture(tex(mat.emissiveMap, srgb: true), index: 6)
                if data.faceVaryingUVs {
                    encoder.drawPrimitives(type: .triangle, vertexStart: submesh.indexOffset, vertexCount: submesh.indexCount)
                } else {
                    encoder.drawIndexedPrimitives(
                        type: .triangle,
                        indexCount: submesh.indexCount,
                        indexType: .uint32,
                        indexBuffer: data.indices,
                        indexBufferOffset: submesh.indexOffset * 4
                    )
                }
            }
            var blendedDraws: [(depth: Float, model: simd_float4x4, data: Buffers, textures: [DecodedTexture], submesh: Submesh, uniform: PBRMaterialUniform)] = []
            if !draws.isEmpty {
                let camCenter = SIMD3(camera[3].x, camera[3].y, camera[3].z)
                let camBack = SIMD3(camera[2].x, camera[2].y, camera[2].z)
                let camDist = camera[2].w
                encoder.setDepthStencilState(writeDepth)
                camera.withUnsafeBytes { raw in
                    encoder.setVertexBytes(raw.baseAddress!, length: raw.count, index: 3)
                    encoder.setFragmentBytes(raw.baseAddress!, length: raw.count, index: 0)
                }
                var boundPipeline = 0 // 1 = legacy, 2 = pbrOpaque
                for draw in draws {
                    let data = draw.buffers
                    if !data.isPBR {
                        if boundPipeline != 1 {
                            encoder.setRenderPipelineState(triangles)
                            boundPipeline = 1
                        }
                        var model = draw.model
                        var flags: UInt32 = (data.colors == nil ? 0 : 1) | (data.normals == nil ? 0 : 2)
                        encoder.setVertexBuffer(data.vertices, offset: 0, index: 0)
                        encoder.setVertexBuffer(data.colors ?? data.vertices, offset: 0, index: 1)
                        encoder.setVertexBytes(&model, length: 64, index: 2)
                        encoder.setVertexBytes(&flags, length: 4, index: 4)
                        encoder.setVertexBuffer(data.normals ?? data.vertices, offset: 0, index: 5)
                        encoder.drawIndexedPrimitives(type: .triangle, indexCount: data.count, indexType: .uint32,
                                                      indexBuffer: data.indices, indexBufferOffset: 0)
                    } else {
                        for submesh in data.submeshes {
                            if let solidUniform = submesh.solidUniform {
                                if boundPipeline != 2 {
                                    encoder.setRenderPipelineState(pbrOpaque)
                                    boundPipeline = 2
                                }
                                encodePBRSubmesh(model: draw.model, data: data, textures: draw.textures, submesh: submesh, uniform: solidUniform)
                            }
                            if let blendUniform = submesh.blendUniform {
                                let d = camDist - simd_dot(draw.worldCenter - camCenter, camBack)
                                blendedDraws.append((d, draw.model, data, draw.textures, submesh, blendUniform))
                            }
                        }
                    }
                }
                encoder.setDepthStencilState(readDepth)
            }
            if count > 0 {
                encoder.setVertexBuffer(activeProjected, offset: 0, index: 0)
                if compactShadow {
                    encoder.setRenderPipelineState(draws.isEmpty ? shadow : depthShadow)
                } else {
                    encoder.setRenderPipelineState(draws.isEmpty ? render : depthSplats)
                    encoder.setVertexBuffer(useOcclusion ? compactOrder! : order, offset: 0, index: 1)
                }
                encoder.drawPrimitives(type: .triangleStrip, indirectBuffer: arguments, indirectBufferOffset: 0)
            }
            if !blendedDraws.isEmpty {
                blendedDraws.sort { $0.depth > $1.depth }
                encoder.setDepthStencilState(readDepth)
                encoder.setRenderPipelineState(pbrBlend)
                camera.withUnsafeBytes { raw in
                    encoder.setVertexBytes(raw.baseAddress!, length: raw.count, index: 3)
                    encoder.setFragmentBytes(raw.baseAddress!, length: raw.count, index: 0)
                }
                for item in blendedDraws {
                    encodePBRSubmesh(model: item.model, data: item.data, textures: item.textures, submesh: item.submesh, uniform: item.uniform)
                }
            }
        }
        guard skybox else {
            if interactive {
                layers = nil
                depthTargets[1] = nil
                reflectionReuse = nil
            }
            try drawScene(into: texture, clearColor: background, optimized: optimized)
            return cmd
        }
        // A land pass can overwrite the same storage as a water reflection.
        if interactive && (!optimized || surface != .water) { reflectionReuse = nil }
        let city, reflection: MTLTexture
        if interactive, let layers, layers.camera == camera, layers.transforms == transforms, layers.optimized == optimized,
           layers.selectedLODs == selectedLODs,
           layers.scene.elementsEqual(scene, by: { $0.geometry === $1.geometry && $0.model == $1.model }) {
            (city, reflection) = (layers.city, layers.reflection)
        } else {
            let transparent = MTLClearColorMake(0, 0, 0, 0)
            city = try targetTexture(width: texture.width, height: texture.height,
                                     depth: false, previous: layers?.city)
            try drawScene(into: city, clearColor: transparent, optimized: optimized)
            if surface == .sky || (surface != .water && strength == 0) {
                if interactive { depthTargets[1] = nil }
                reflection = city // Unused texture slot.
            } else if optimized && surface == .water, var reuse = reflectionReuse,
                      reuse.keyCamera == camera, reuse.age < 2,
                      reuse.ranges == (transforms.isEmpty ? [0..<count] : transforms.map(\.range)),
                      reuse.texture.width == max(1, texture.width / 4),
                      reuse.texture.height == max(1, texture.height / 4),
                      reuse.scene.elementsEqual(scene, by: { $0.geometry === $1.geometry && $0.model == $1.model }) {
                // Reuse the prior water reflection for 2 of every 3 frames.
                // Camera, lighting (encoded in the camera uniforms), scene
                // topology, and framing must match; transform-only changes
                // are allowed and the reflection lags them by at most
                // 2 frames. The water composite below still runs every frame.
                reuse.age += 1
                reflectionReuse = reuse
                reflection = reuse.texture
            } else {
                let divisor = optimized ? 4 : 2
                // Sky-only frames bind the foreground in both slots. Never
                // overwrite it, even if both dimensions round down to 1 px.
                let previous = layers?.reflection
                reflection = try targetTexture(width: max(1, texture.width / divisor),
                                               height: max(1, texture.height / divisor),
                                               depth: false, previous: previous === city ? nil : previous)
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
                // Focal scale must match the actual reflection texture
                // size (half at divisor 2, quarter at divisor 4), not a
                // hardcoded half.
                camera[4] = SIMD4(Float(reflection.width), Float(reflection.height),
                                  camera[4].z * Float(reflection.width) / Float(texture.width), coefficients)
                try drawScene(into: reflection, clearColor: transparent, slot: 1, optimized: optimized)
                camera = original
                if optimized && surface == .water {
                    reflectionReuse = ReflectionReuse(
                        keyCamera: original, scene: scene,
                        ranges: transforms.isEmpty ? [0..<count] : transforms.map(\.range),
                        texture: reflection, age: 0)
                }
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
        if interactive { layers = (camera, scene, transforms, optimized, selectedLODs, city, reflection) }
        return cmd
    }
}
