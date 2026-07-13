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
    ZStack {
        ContentView()
        Text("Hello World!")
            .font(.system(size: 75, weight: .bold, design: .rounded))
            .foregroundStyle(Color.white)
            .shadow(color: Color.black, radius: 10, x: 0, y: 0)
    }
}
