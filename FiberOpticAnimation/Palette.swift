import simd

/// Colors sampled from the reference photo: deep navy background,
/// blue/cyan strands with occasional gold, near-white sparkles.
enum Palette {
    static let backgroundClear = SIMD3<Float>(0.006, 0.014, 0.036)

    /// (color, relative weight) — ~88% blues/cyans, ~12% golds.
    static let fiberColors: [(color: SIMD3<Float>, weight: Float)] = [
        (rgb(0x1246A8), 0.16),  // deep blue
        (rgb(0x1B7FE8), 0.30),  // azure
        (rgb(0x35B8FF), 0.26),  // sky blue
        (rgb(0x6FE3FF), 0.16),  // cyan
        (rgb(0xFFB53D), 0.08),  // gold
        (rgb(0xFF9A1F), 0.04),  // amber
    ]

    static func rgb(_ hex: UInt32) -> SIMD3<Float> {
        SIMD3(Float((hex >> 16) & 0xFF) / 255,
              Float((hex >> 8) & 0xFF) / 255,
              Float(hex & 0xFF) / 255)
    }

    static func randomFiberColor<T: RandomNumberGenerator>(using rng: inout T) -> SIMD3<Float> {
        let total = fiberColors.reduce(Float(0)) { $0 + $1.weight }
        var r = Float.random(in: 0..<total, using: &rng)
        for entry in fiberColors {
            if r < entry.weight { return entry.color }
            r -= entry.weight
        }
        return fiberColors[0].color
    }
}
