import SwiftUI
import MetalKit
import simd
import ImageIO
import UniformTypeIdentifiers
#if os(macOS)
import AppKit
#else
import UIKit
#endif

// MARK: - Metal Renderer

/// MTKView delegate: owns the pipelines and draws the scene each frame.
///
/// Draw order (all onto the navy gradient):
///   background → floor-reflection pass (ribbons + particles, mirrored,
///   faded, extra blur) → main pass (ribbons + particles).
/// Everything glowing uses additive blending, so draw order within the
/// glow passes doesn't matter and no depth buffer is needed.
final class Renderer: NSObject, MTKViewDelegate {
    
    // MARK: - Types & Constants
    
    enum RendererError: Error {
        case initializationFailed(String)
    }
    
    /// Every tunable number of the render setup, in one place.
    private enum Config {
        // Camera
        static let cameraPos = SIMD3<Float>(6.0, 16.5, 13.0)
        static let cameraTarget = SIMD3<Float>(-4.0, 0.0, -12.0)
        static let cameraUp = SIMD3<Float>(0.0, 1.0, 0.0)
        static let fovYDegrees: Float = 55
        static let nearPlane: Float = 0.1
        static let farPlane: Float = 440
        
        // Depth of field
        static let focusDist: Float = 42
        static let cocScale: Float = 1.4
        
        // Post-processing
        static let bloomIntensity: Float = 0.9
        static let exposure: Float = 1.15
        static let saturation: Float = 1.35
        
        // Scene passes
        static let clearColor = MTLClearColor(red: 0.006, green: 0.014, blue: 0.036, alpha: 1)
        static let reflectionAlpha: Float = 0.40
        static let reflectionExtraCoc: Float = 0.04
        
        static let maxInFlight = 3
        static let hdrFormat = MTLPixelFormat.rgba16Float
    }
    
    /// Groups all pipelines to keep the class scope clean.
    private struct Pipelines {
        let background: MTLRenderPipelineState
        let ribbon: MTLRenderPipelineState
        let particle: MTLRenderPipelineState
        let prefilter: MTLRenderPipelineState
        let blurH: MTLRenderPipelineState
        let blurV: MTLRenderPipelineState
        let composite: MTLRenderPipelineState
    }
    
    /// Groups dynamic render targets that rebuild on resize.
    private struct RenderTargets {
        let scene: MTLTexture
        let bloomA: MTLTexture
        let bloomB: MTLTexture
    }

    // MARK: - Dependencies & State
    
    // Core Metal (Now safely immutable constants)
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipelines: Pipelines
    
    // Render Targets
    private var targets: RenderTargets?
    
    // Triple-buffering state
    private let inFlight = DispatchSemaphore(value: Config.maxInFlight)
    private let instanceRing: MTLBuffer
    private let instanceSliceLength: Int
    private var bufferIndex = 0
    
    // Simulation state
    private var field = FiberField()
    private var time: Float = 0
    private var lastTime: CFTimeInterval = CACurrentMediaTime()
    private let timeScale: Float

    // MARK: - Initialization
    
    init?(device: MTLDevice, pixelFormat: MTLPixelFormat) {
        self.device = device
        
        // 1. Safe command queue creation
        guard let commandQueue = device.makeCommandQueue() else {
            print("❌ Error: Failed to create Metal command queue.")
            return nil
        }
        self.queue = commandQueue
        
        // 2. Safe library loading
        guard let library = device.makeDefaultLibrary() else {
            print("❌ Error: Could not load default Metal library. Check your target membership.")
            return nil
        }
        
        // 3. Motion settings via cross-platform check
        #if os(macOS)
        let reduceMotion = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        #else
        let reduceMotion = UIAccessibility.isReduceMotionEnabled
        #endif
        self.timeScale = reduceMotion ? 0 : 1
        
        // 4. Buffer calculations
        let instanceLength = MemoryLayout<StreakInstance>.stride * FiberField.maxInstances
        self.instanceSliceLength = (instanceLength + 255) & ~255 // 256-byte aligned slices
        
        let totalBufferSize = self.instanceSliceLength * Config.maxInFlight
        guard let buffer = device.makeBuffer(length: totalBufferSize, options: .storageModeShared) else {
            print("❌ Error: Failed to allocate instance buffer.")
            return nil
        }
        self.instanceRing = buffer
        
        // 5. Pipeline Generation (Catch errors gracefully)
        do {
            self.pipelines = try Self.buildPipelines(device: device, library: library, pixelFormat: pixelFormat)
        } catch {
            print("❌ Error: Pipeline creation failed. \(error.localizedDescription)")
            return nil
        }
        
        super.init()
    }
    
    // MARK: - Pipeline Setup
    
    private static func buildPipelines(device: MTLDevice, library: MTLLibrary, pixelFormat: MTLPixelFormat) throws -> Pipelines {
        func make(_ vertex: String, _ fragment: String, format: MTLPixelFormat, additive: Bool) throws -> MTLRenderPipelineState {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.label = vertex
            descriptor.vertexFunction = library.makeFunction(name: vertex)
            descriptor.fragmentFunction = library.makeFunction(name: fragment)
            
            let attachment = descriptor.colorAttachments[0]!
            attachment.pixelFormat = format
            
            if additive {
                attachment.isBlendingEnabled = true
                attachment.rgbBlendOperation = .add
                attachment.alphaBlendOperation = .add
                attachment.sourceRGBBlendFactor = .one
                attachment.destinationRGBBlendFactor = .one
                attachment.sourceAlphaBlendFactor = .one
                attachment.destinationAlphaBlendFactor = .one
            }
            return try device.makeRenderPipelineState(descriptor: descriptor)
        }
        
        return Pipelines(
            background: try make("backgroundVertex", "backgroundFragment", format: Config.hdrFormat, additive: false),
            ribbon:     try make("ribbonVertex", "ribbonFragment", format: Config.hdrFormat, additive: true),
            particle:   try make("particleVertex", "particleFragment", format: Config.hdrFormat, additive: true),
            prefilter:  try make("fullscreenVertex", "bloomPrefilter", format: Config.hdrFormat, additive: false),
            blurH:      try make("fullscreenVertex", "bloomBlurHorizontal", format: Config.hdrFormat, additive: false),
            blurV:      try make("fullscreenVertex", "bloomBlurVertical", format: Config.hdrFormat, additive: false),
            composite:  try make("fullscreenVertex", "compositeFragment", format: pixelFormat, additive: false)
        )
    }
    
    // MARK: - Resource Management
    
    private func ensureTextures(width: Int, height: Int) {
        guard width > 0, height > 0 else { return }
        
        if let current = targets, current.scene.width == width, current.scene.height == height {
            return // Textures are already the correct size
        }
        
        func createTexture(_ w: Int, _ h: Int) -> MTLTexture {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: Config.hdrFormat,
                width: max(w, 1),
                height: max(h, 1),
                mipmapped: false
            )
            desc.usage = [.renderTarget, .shaderRead]
            desc.storageMode = .private
            return device.makeTexture(descriptor: desc)!
        }
        
        targets = RenderTargets(
            scene: createTexture(width, height),
            bloomA: createTexture(width / 2, height / 2),
            bloomB: createTexture(width / 2, height / 2)
        )
    }
    
    // MARK: - MTKViewDelegate
    
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        ensureTextures(width: Int(size.width), height: Int(size.height))
    }
    
    func draw(in view: MTKView) {
        // 1. Acquire resources
        guard let drawable = view.currentDrawable,
              let commandBuffer = queue.makeCommandBuffer(),
              let targets = targets else { return }
        
        inFlight.wait()
        let semaphore = inFlight
        commandBuffer.addCompletedHandler { _ in
            semaphore.signal()
        }
        // 2. Advance time safely
        let now = CACurrentMediaTime()
        let dt = Float(now - lastTime)
        lastTime = now
        
        let scaledDt = dt * timeScale
        time += scaledDt
        field.update(dt: scaledDt)
        
        // 3. Update Ring Buffer
        bufferIndex = (bufferIndex + 1) % Config.maxInFlight
        let instanceOffset = bufferIndex * instanceSliceLength
        
        // Safer memory binding using `advanced(by:)`
        let instanceBase = instanceRing.contents()
            .advanced(by: instanceOffset)
            .assumingMemoryBound(to: StreakInstance.self)
        
        var instanceSpan = UnsafeMutableBufferPointer(start: instanceBase, count: FiberField.maxInstances)
        let streakCount = field.fillInstances(into: &instanceSpan)
        
        // 4. Uniforms Setup
        var uniforms = makeUniforms(drawableSize: view.drawableSize)
        
        // 5. Build Render Graph
        let targetDesc = MTLRenderPassDescriptor()
        targetDesc.colorAttachments[0].texture = drawable.texture
        targetDesc.colorAttachments[0].loadAction = .dontCare
        targetDesc.colorAttachments[0].storeAction = .store
        
        encodeFrame(commandBuffer: commandBuffer, targets: targets, uniforms: &uniforms,
                    instanceOffset: instanceOffset, streakCount: streakCount,
                    finalTarget: targetDesc)
        
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
    
    // MARK: - Rendering Passes
    
    /// Full frame: HDR scene → bloom prefilter → blur H → blur V → composite.
    private func encodeFrame(commandBuffer: MTLCommandBuffer, targets: RenderTargets, uniforms: inout Uniforms,
                             instanceOffset: Int, streakCount: Int, finalTarget: MTLRenderPassDescriptor) {
        
        // 1. Scene Pass
        let scenePass = MTLRenderPassDescriptor()
        scenePass.colorAttachments[0].texture = targets.scene
        scenePass.colorAttachments[0].loadAction = .clear
        scenePass.colorAttachments[0].storeAction = .store
        scenePass.colorAttachments[0].clearColor = Config.clearColor
        
        if let sceneEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: scenePass) {
            encodeScene(encoder: sceneEncoder, uniforms: &uniforms, instanceOffset: instanceOffset, streakCount: streakCount)
            sceneEncoder.endEncoding()
        }
        
        // 2. Post-processing Passes (Bloom)
        fullscreenPass(commandBuffer, pipeline: pipelines.prefilter, into: targets.bloomA, sources: [targets.scene])
        fullscreenPass(commandBuffer, pipeline: pipelines.blurH, into: targets.bloomB, sources: [targets.bloomA])
        fullscreenPass(commandBuffer, pipeline: pipelines.blurV, into: targets.bloomA, sources: [targets.bloomB])
        
        // 3. Composite Pass (To Screen)
        if let composite = commandBuffer.makeRenderCommandEncoder(descriptor: finalTarget) {
            composite.setRenderPipelineState(pipelines.composite)
            composite.setFragmentTexture(targets.scene, index: 0)
            composite.setFragmentTexture(targets.bloomA, index: 1)
            composite.setFragmentBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
            composite.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            composite.endEncoding()
        }
    }
    
    private func fullscreenPass(_ commandBuffer: MTLCommandBuffer, pipeline: MTLRenderPipelineState,
                                into targetTexture: MTLTexture, sources: [MTLTexture]) {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = targetTexture
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        encoder.setRenderPipelineState(pipeline)
        
        for (i, texture) in sources.enumerated() {
            encoder.setFragmentTexture(texture, index: i)
        }
        
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }
    
    private func encodeScene(encoder: MTLRenderCommandEncoder, uniforms: inout Uniforms,
                             instanceOffset: Int, streakCount: Int) {
        encoder.setRenderPipelineState(pipelines.background)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        
        guard streakCount > 0 else { return }
        
        let passes = [
            PassParams(mirror: -1, alphaScale: Config.reflectionAlpha, extraCoc: Config.reflectionExtraCoc, pad: 0), // Floor reflection
            PassParams(mirror: 1, alphaScale: 1.0, extraCoc: 0, pad: 0) // Main scene
        ]
        
        for var pass in passes {
            encoder.setVertexBuffer(instanceRing, offset: instanceOffset, index: 0)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
            encoder.setVertexBytes(&pass, length: MemoryLayout<PassParams>.stride, index: 2)
            
            encoder.setRenderPipelineState(pipelines.ribbon)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0,
                                   vertexCount: Int(kRibbonSamples) * 2, instanceCount: streakCount)
            
            encoder.setRenderPipelineState(pipelines.particle)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6,
                                   instanceCount: streakCount * Int(kParticlesPerStreak))
        }
    }
    
    // MARK: - Camera setup
    
    private func makeUniforms(drawableSize: CGSize) -> Uniforms {
        let aspect = Float(drawableSize.width / max(drawableSize.height, 1))
        
        let viewMatrix = simd_float4x4.lookAt(eye: Config.cameraPos, center: Config.cameraTarget, up: Config.cameraUp)
        let projMatrix = simd_float4x4.perspective(fovY: Config.fovYDegrees * .pi / 180, aspect: aspect,
                                                   near: Config.nearPlane, far: Config.farPlane)
        
        // Rows of the view matrix = camera basis vectors, for billboards.
        let right = SIMD4<Float>(viewMatrix.columns.0.x, viewMatrix.columns.1.x, viewMatrix.columns.2.x, 0)
        let up    = SIMD4<Float>(viewMatrix.columns.0.y, viewMatrix.columns.1.y, viewMatrix.columns.2.y, 0)
        
        return Uniforms(
            viewProj: projMatrix * viewMatrix,
            cameraPos: SIMD4(Config.cameraPos, 1),
            cameraRight: right,
            cameraUp: up,
            time: time,
            focusDist: Config.focusDist,
            cocScale: Config.cocScale,
            globalAlpha: 1,
            bloomIntensity: Config.bloomIntensity,
            exposure: Config.exposure,
            saturation: Config.saturation,
            pad: 0
        )
    }
}

// MARK: - Matrix Extensions

/// Moving standard matrix generation to extensions keeps rendering logic clean and decoupled.
private extension simd_float4x4 {
    static func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
        let y = 1 / tan(fovY * 0.5)
        let x = y / aspect
        let z = far / (near - far)
        return simd_float4x4(columns: (
            SIMD4(x, 0, 0, 0),
            SIMD4(0, y, 0, 0),
            SIMD4(0, 0, z, -1),
            SIMD4(0, 0, z * near, 0)
        ))
    }
    
    static func lookAt(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
        let f = simd_normalize(center - eye)
        let r = simd_normalize(simd_cross(f, up))
        let u = simd_cross(r, f)
        return simd_float4x4(columns: (
            SIMD4(r.x, u.x, -f.x, 0),
            SIMD4(r.y, u.y, -f.y, 0),
            SIMD4(r.z, u.z, -f.z, 0),
            SIMD4(-simd_dot(r, eye), -simd_dot(u, eye), simd_dot(f, eye), 1)
        ))
    }
}

// MARK: - Preview

#Preview {
    ContentView()
}
