import simd

// --- PRNG Engine: Xoroshiro128+ ---
// Implements the Xoroshiro128+ (XOR/rotate/shift/rotate) pseudo-random number
// generator. This is the gold standard for high-performance, non-cryptographic
// simulations, providing excellent statistical quality with minimal CPU cycles.
//
// Logic Flow:
// 1. Seeding (SplitMix64): Safely expands a single 64-bit seed into a robust
//    128-bit state. This guarantees the PRNG never initializes in an invalid
//    all-zero state and prevents initial seed correlation.
// 2. Scrambling: Computes the next pseudo-random value using a fast 64-bit
//    addition of the current state vectors (the '+' in Xoroshiro128+).
// 3. State Mutation: Advances the internal 128-bit state matrix using a highly
//    optimized sequence of bitwise shifts, XORs, and rotations.
//
// Efficiency Note: Utilizes Swift's @inline(__always) attribute and unchecked
// bitwise operators (&+, &<<, etc.) to eliminate bounds-checking and function-call
// overhead, ensuring maximum throughput during heavy procedural generation loops.
struct Xoroshiro128Plus: RandomNumberGenerator {
    private var s0: UInt64
    private var s1: UInt64
    
    /// Initializes the 128-bit state. The state must never be completely zero.
    /// We use the SplitMix64 algorithm internally just to hash the initial seed safely.
    init(seed: UInt64 = UInt64.random(in: 1...UInt64.max)) {
        func splitMix(_ z: inout UInt64) -> UInt64 {
            z &+= 0x9e3779b97f4a7c15
            var x = z
            x = (x ^ (x &>> 30)) &* 0xbf58476d1ce4e5b9
            x = (x ^ (x &>> 27)) &* 0x94d049bb133111eb
            return x ^ (x &>> 31)
        }
        
        var seedState = seed
        self.s0 = splitMix(&seedState)
        self.s1 = splitMix(&seedState)
    }
    
    // @inline(__always) forces the compiler to inject this math directly into
    // your render loop, completely bypassing function-call overhead.
    @inline(__always)
    mutating func next() -> UInt64 {
        let s0 = self.s0
        var s1 = self.s1
        
        // The '+' scrambler
        let result = s0 &+ s1
        
        s1 ^= s0
        
        // Rotate Left 24, XOR, Shift Left 16
        self.s0 = ((s0 &<< 24) | (s0 &>> 40)) ^ s1 ^ (s1 &<< 16)
        
        // Rotate Left 37
        self.s1 = ((s1 &<< 37) | (s1 &>> 27))
        
        return result
    }
}


// --- Simulation Engine: Fiber Field ---
// CPU-side simulation managing the lifecycle, kinematics, and state of glowing
// streaks traveling along continuous fiber paths. It tracks 96 individual fibers,
// each capable of hosting up to 8 active streaks simultaneously.
//
// Logic Flow:
// 1. Initialization & Pre-roll: Pre-allocates all memory instantly, then forces
//    the simulation forward by 720 frames. This ensures the system begins in a
//    visually mature, fully populated state rather than starting completely empty.
// 2. Kinematic Update: Advances the position (`headT`) of all active streaks
//    based on their parent fiber's speed and the elapsed delta time.
// 3. Lifecycle Management (Ring Buffer): Reaps dead streaks that have moved beyond
//    the visible bounds, and spawns new streaks at the tail end if there is enough
//    gap distance and available capacity.
// 4. GPU Instancing: Flattens the active, nested fiber/streak relationships into
//    a single contiguous buffer of `StreakInstance` structs for the Metal vertex shader.
//
// Efficiency Note: This is built strictly using Data-Oriented Design (DOD).
// Nested dynamic arrays are replaced with two flat `ContiguousArray`s (Trivial/POD types),
// completely eliminating Swift's Copy-on-Write (CoW) overhead, ARC traffic, and
// heap allocations in the hot loop. Streaks are managed using an O(1) ring buffer
// per fiber, meaning "deleting" or "spawning" a streak is just an integer increment,
// maximizing CPU cache hits and minimizing latency.
struct FiberField {
    static let fiberCount = 96
    static let maxStreaksPerFiber = 8
    static var maxInstances: Int { fiberCount * maxStreaksPerFiber }

    private enum Tuning {
        static let mainBundleShare: Float = 0.65
        static let mainGuideRange = 0...6
        static let rightGuideRange = 3...5
        
        static let thickShare: Float = 0.12
        static let bundleSpread: ClosedRange<Float> = -3.0...3.0
        static let heightOffset: ClosedRange<Float> = 0.6...1.1
        static let bowOffset: ClosedRange<Float> = -0.2...0.2
        static let widthThick: ClosedRange<Float> = 0.13...0.20
        static let widthNormal: ClosedRange<Float> = 0.035...0.11
        static let speed: ClosedRange<Float> = 0.06...0.17
        static let brightness: ClosedRange<Float> = 0.65...1.35
        static let seedRange: ClosedRange<Float> = 0...100

        static let streakLength: ClosedRange<Float> = 0.15...0.6
        static let streakGap: ClosedRange<Float> = 0.04...0.3
        static let initialHead: ClosedRange<Float> = 0...1.2
        static let prerollFrames = 720
        static let prerollDt: Float = 1 / 60
    }

    private struct Streak {
        var headT: Float
        var length: Float
        var gap: Float
        var seed: Float
    }

    // Fiber no longer contains an array. It is now a "Trivial" type (POD).
    // This allows ContiguousArray to manipulate memory instantly.
    private struct Fiber {
        var laneX: Float
        var guideIndex: Float
        var bowY: Float
        var baseY: Float
        var width: Float
        var speed: Float
        var seed: Float
        var color: SIMD4<Float>
        
        // Ring buffer state for this fiber's slice of the global streak array
        var streakHead: Int = 0
        var streakCount: Int = 0
    }

    // Two flat arrays. No nested dynamic storage. Zero CoW checks.
    private var fibers: ContiguousArray<Fiber>
    private var streaks: ContiguousArray<Streak>
    private var rng = Xoroshiro128Plus()

    init() {
        // Pre-allocate everything once.
        self.fibers = ContiguousArray(repeating: Fiber(laneX: 0, guideIndex: 0, bowY: 0, baseY: 0, width: 0, speed: 0, seed: 0, color: .zero), count: Self.fiberCount)
        self.streaks = ContiguousArray(repeating: Streak(headT: 0, length: 0, gap: 0, seed: 0), count: Self.maxInstances)

        for i in 0..<Self.fiberCount {
            var fiber = Self.makeFiber(rng: &rng)
            
            // Seed the very first streak at the correct flat index
            let startIdx = i * Self.maxStreaksPerFiber
            streaks[startIdx] = Self.makeStreak(head: .random(in: Tuning.initialHead, using: &rng), rng: &rng)
            
            fiber.streakCount = 1
            fiber.streakHead = 0
            fibers[i] = fiber
        }

        // Pre-roll
        for _ in 0..<Tuning.prerollFrames { update(dt: Tuning.prerollDt) }
    }

    private static func makeFiber(rng: inout Xoroshiro128Plus) -> Fiber {
        let thick = Float.random(in: 0...1, using: &rng) < Tuning.thickShare
        let guideIndex = Float.random(in: 0...1, using: &rng) < Tuning.mainBundleShare
            ? Float(Int.random(in: Tuning.mainGuideRange, using: &rng))
            : Float(Int.random(in: Tuning.rightGuideRange, using: &rng))

        return Fiber(
            laneX: .random(in: Tuning.bundleSpread, using: &rng),
            guideIndex: guideIndex,
            bowY: .random(in: Tuning.bowOffset, using: &rng),
            baseY: .random(in: Tuning.heightOffset, using: &rng),
            width: .random(in: thick ? Tuning.widthThick : Tuning.widthNormal, using: &rng),
            speed: .random(in: Tuning.speed, using: &rng),
            seed: .random(in: Tuning.seedRange, using: &rng),
            color: SIMD4(Palette.randomFiberColor(using: &rng), .random(in: Tuning.brightness, using: &rng)),
            streakHead: 0,
            streakCount: 0
        )
    }

    private static func makeStreak(head: Float, rng: inout Xoroshiro128Plus) -> Streak {
        Streak(headT: head,
               length: .random(in: Tuning.streakLength, using: &rng),
               gap: .random(in: Tuning.streakGap, using: &rng),
               seed: .random(in: Tuning.seedRange, using: &rng))
    }

    mutating func update(dt: Float) {
        // Iterate by index to avoid copying structs back and forth
        for i in fibers.indices {
            let speed = fibers[i].speed
            let startIdx = i * Self.maxStreaksPerFiber
            var count = fibers[i].streakCount
            var head = fibers[i].streakHead

            // 1. Advance all active streaks in this fiber's ring buffer slice
            for j in 0..<count {
                let idx = startIdx + ((head + j) % Self.maxStreaksPerFiber)
                streaks[idx].headT += speed * dt
            }

            // 2. Remove dead streaks (FIFO). We just advance the head pointer! (O(1) cost)
            while count > 0 {
                let idx = startIdx + head
                let streak = streaks[idx]
                if streak.headT - streak.length > 1 {
                    head = (head + 1) % Self.maxStreaksPerFiber
                    count -= 1
                } else {
                    break // Streaks are ordered, so if this one is alive, the rest are too
                }
            }

            // 3. Spawn a new streak behind the last one if there is room
            if count > 0 {
                let lastIdx = startIdx + ((head + count - 1) % Self.maxStreaksPerFiber)
                let last = streaks[lastIdx]
                let tail = last.headT - last.length
                
                if tail >= last.gap, count < Self.maxStreaksPerFiber {
                    let newIdx = startIdx + ((head + count) % Self.maxStreaksPerFiber)
                    streaks[newIdx] = Self.makeStreak(head: tail - last.gap, rng: &rng)
                    count += 1
                }
            } else {
                // If the fiber completely emptied out, start fresh
                let newIdx = startIdx + head
                streaks[newIdx] = Self.makeStreak(head: 0, rng: &rng)
                count += 1
            }

            // Save ring buffer state back to the fiber
            fibers[i].streakCount = count
            fibers[i].streakHead = head
        }
    }

    func fillInstances(into span: inout UnsafeMutableBufferPointer<StreakInstance>) -> Int {
        var n = 0
        for i in 0..<Self.fiberCount {
            let fiber = fibers[i]
            let startIdx = i * Self.maxStreaksPerFiber
            
            for j in 0..<fiber.streakCount {
                let idx = startIdx + ((fiber.streakHead + j) % Self.maxStreaksPerFiber)
                let streak = streaks[idx]
                
                if streak.headT > 0, n < Self.maxInstances {
                    span[n] = StreakInstance(
                        color: fiber.color,
                        laneX: fiber.laneX,
                        guideIndex: fiber.guideIndex,
                        bowY: fiber.bowY,
                        baseY: fiber.baseY,
                        headT: streak.headT,
                        length: streak.length,
                        width: fiber.width,
                        seed: streak.seed,
                        fiberSeed: fiber.seed,
                        pad0: 0, pad1: 0, pad2: 0)
                    n += 1
                }
            }
        }
        return n
    }
}
