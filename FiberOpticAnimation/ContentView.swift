import SwiftUI

@main struct MyApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
        }
#if os(macOS)
        .windowStyle(.hiddenTitleBar)
#endif
    }
}

struct ContentView: View {
    var body: some View {
        FiberOpticView()
            .background(Color(red: 0.006, green: 0.014, blue: 0.036))
            .ignoresSafeArea()
    }
}

#Preview {
    ContentView()
}
