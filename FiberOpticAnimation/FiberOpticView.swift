import SwiftUI
import MetalKit

/// SwiftUI wrapper around an MTKView driven by `Renderer`.
/// Works on both iOS and macOS.
@MainActor
struct FiberOpticView {
    // Define your rendering configuration as constants
    private let pixelFormat: MTLPixelFormat = .bgra8Unorm

    func makeCoordinator() -> Renderer {
        guard let device = MTLCreateSystemDefaultDevice(),
              let renderer = Renderer(device: device, pixelFormat: pixelFormat) else {
            fatalError("Metal is not supported on this device.")
        }
        return renderer
    }

    private func makeMTKView(coordinator: Renderer) -> MTKView {
        let view = MTKView()
        // The coordinator is the single source of truth for the device!
        view.device = coordinator.device
        view.colorPixelFormat = pixelFormat
        view.clearColor = MTLClearColor(red: 0.006, green: 0.014, blue: 0.036, alpha: 1)
        view.preferredFramesPerSecond = 120
        view.delegate = coordinator
        return view
    }
}

#if os(macOS)
extension FiberOpticView: NSViewRepresentable {
    func makeNSView(context: Context) -> MTKView { makeMTKView(coordinator: context.coordinator) }
    func updateNSView(_ nsView: MTKView, context: Context) {}
}
#else
extension FiberOpticView: UIViewRepresentable {
    func makeUIView(context: Context) -> MTKView { makeMTKView(coordinator: context.coordinator) }
    func updateUIView(_ uiView: MTKView, context: Context) {}
}
#endif
