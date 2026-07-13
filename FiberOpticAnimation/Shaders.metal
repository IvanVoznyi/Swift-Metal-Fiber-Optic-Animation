#include <metal_stdlib>
#include "ShaderTypes.h"
using namespace metal;

// MARK: - Tuning constants
// Every magic number lives here, grouped by the effect it drives.

namespace Math {
    constant float pi  = 3.14159265;
    constant float tau = 6.2831853;
}

namespace Path {
    constant float tangentStep    = 0.01;   // Δt for the guide tangent estimate
    constant float lateralWiggleAmp   = 0.6;    // organic sideways sway (world units)
    constant float lateralWiggleFreq  = 5.0;
    constant float lateralWiggleSeedScale = 12.9;
    constant float heightCenter   = 0.8;    // baseY value that sits exactly on the guide
    constant float heightScale    = 0.8;    // how strongly baseY offsets from the guide
    constant float heightWiggleAmp    = 0.05;
    constant float heightWiggleFreq   = 9.0;
}

namespace Dof {
    constant float nearDistFloor  = 2.0;    // avoids the near blur exploding at the lens
    constant float farRampScale   = 0.55;   // fraction of focusDist over which back blur saturates
    constant float cocMax         = 1.6;
}

namespace Background {
    constant float3 darkColor     = float3(0.010, 0.022, 0.055);
    constant float3 bandColor     = float3(0.035, 0.085, 0.180);
    constant float  bandCenterY   = 0.55;   // vertical position of the hazy glow band
    constant float  bandSharpness = 2.6;
    constant float  centerSharpness = 1.8;  // horizontal falloff of the band
    constant float  centerFloor   = 0.30;   // band strength at the frame edges
    constant float  centerGain    = 0.70;   // extra band strength at the center
    constant float  bandStrength  = 0.5;
}

namespace Ribbon {
    constant float degenerateSpan = 1e-4;   // streak interval below this is culled
    constant float tangentDt      = 0.004;  // Δt for the extrusion tangent
    constant float axisFadeStart  = 0.06;   // fade quads whose tangent points at the camera
    constant float axisFadeEnd    = 0.22;
    constant float tailTaperMin   = 0.35;   // width multiplier at the tail
    constant float tailTaperSpan  = 0.35;   // sAlong range over which the taper eases in
    constant float cocWidthGain   = 0.30;   // how much defocus widens the ribbon
    constant float focusFadeGain  = 2.0;    // alpha loss per unit of defocus
    constant float depthDimFloor  = 0.40;   // brightness of the far tail end
    constant float depthDimSpan   = 0.7;    // t range over which brightness ramps up
    constant float envelopeFadeIn = 0.03;   // t fade at the path start
    constant float envelopeFadeOutStart = 0.96;
    constant float softGain       = 1.2;    // coc → softness for the fragment profile
    constant float featherBase    = 0.04;   // end feather length when sharp
    constant float featherSoftGain    = 0.16;   // extra feather when defocused
    constant float featherHeadBase    = 0.97;
    constant float featherHeadSoftGain = 0.15;
    constant float reflectionHeightFade = 0.40; // reflection alpha decay per unit height
    // Fragment profile:
    constant float coreSharpFocus = 14.0;   // gaussian core exponent, in focus
    constant float coreSharpSoft  = 3.0;    // …fully defocused
    constant float haloGain       = 0.32;
    constant float haloSharp      = 2.2;
    constant float rampFloor      = 0.15;   // tail brightness of the head ramp
    constant float rampGain       = 0.85;
    constant float hotStart       = 0.82;   // sAlong where the head starts burning white
    constant float hotSoftLoss    = 0.6;    // defocus reduces the hot cap
    constant float3 hotTint       = float3(1.25, 1.35, 1.45);
    constant float hotTintFloor   = 0.55;   // per-channel floor of the whitened head color
    constant float hotMixGain     = 0.85;
    constant float intensity      = 1.5;    // overall HDR output gain
}

namespace Sparkle {
    constant float seedStride     = 91.7;   // decorrelates particles across streaks
    constant float indexStride    = 17.03;
    constant float scatterAmp     = 0.30;   // off-path scatter (world units)
    constant float sizeMin        = 0.09;
    constant float sizeMax        = 0.24;
    constant float cocSizeGain    = 0.50;   // defocus grows the bokeh disk
    constant float twinkleFloor   = 0.55;
    constant float twinkleAmp     = 0.45;
    constant float twinkleFreqMin = 2.0;
    constant float twinkleFreqMax = 7.0;
    constant float focusFadeGain  = 1.3;    // alpha loss per unit of defocus (squared)
    constant float reflectionHeightFade = 0.6;
    constant float reflectionDim  = 0.9;
    constant float3 whiteTint     = float3(0.92, 0.97, 1.0);
    constant float whiteMix       = 0.55;   // sparkles are mostly near-white
    // Fragment profile:
    constant float coreSharp      = 9.0;    // gaussian exponent, in focus
    constant float coreGain       = 1.6;
    constant float diskEdgeSharp  = 0.25;   // bokeh disk edge when barely defocused
    constant float diskEdgeSoft   = 0.75;   // …fully defocused
    constant float diskGain       = 0.5;
    constant float intensity      = 3.0;    // overall HDR output gain
}

namespace Bloom {
    constant float tapOffset      = 0.5;    // half-texel shift for the 4-tap box filter
    constant float boxAverage     = 0.25;
    constant float kneeStart      = 0.18;   // luma soft-knee: below this nothing blooms
    constant float kneeEnd        = 0.75;   // …above this everything blooms
    constant float blurStepTexels = 1.5;    // 1.5-texel steps double the kernel via bilinear
    constant float3 lumaWeights   = float3(0.299, 0.587, 0.114);
    constant float gauss[5]       = { 0.227027, 0.1945946, 0.1216216, 0.0540541, 0.0162162 };
}

namespace Tonemap {  // Narkowicz ACES filmic curve fit
    constant float a = 2.51;
    constant float b = 0.03;
    constant float c = 2.43;
    constant float d = 0.59;
    constant float e = 0.14;
}

// MARK: - Helpers

static float hash1(float n) { return fract(sin(n) * 43758.5453123); }

// MARK: - Guide curves

// --- The Spatial Backbone Matrix (Trajectory Spline Control Points) ---
// Defines the master 3D world-space coordinates that govern the trajectory of every
// fiber path in the scene. Each row represents a unique guide curve, while the columns
// represent the ordered control points required for Catmull-Rom spline interpolation.
// Hard-coding these points ensures deterministic, consistent fiber flow, and allows
// for precise artist-driven composition without the overhead of external asset loading
// or run-time procedural generation.
//
// 1. The Spline Topology (Catmull-Rom Interp):
//    - The rendering pipeline uses these knots to reconstruct smooth, continuous curves
//      using C^1 continuous interpolation.
//    - By defining specific control points, we generate "lanes" of movement where fibers
//      can cluster. This creates the illusion of organic, flowing light ribbons
//      that naturally traverse the screen depth.
//
// 2. Coordinate Mapping (x, y, z):
//    - x (Horizontal): Lateral placement across the viewport. Range \approx [-80, 80].
//    - y (Vertical): The base height relative to the ground plane. Range \approx [0.2, 1.4].
//    - z (Depth): Forward distance. Negative values represent points deep in the
//      background (z < 0), while positive values represent segments passing the camera
//      (z > 0).
//
// 3. Structural Breakdown:
//    - Rows 0–2: The "Main Flow" highway, creating the central S-curve composition.
//    - Rows 3–5: The "Orbital Flow," defining the ellipse/circular paths that frame
//      the sides of the composition.
//    - Row 6: The "Deep Backstrand," a specific, lone trajectory providing distant
//      parallax depth.
//
// 4. Editing Workflow:
//    - To reshape the entire visual composition, update these triplets. Because these
//      are baked into the binary at compile-time, reshaping the scene is instantaneous,
//      making this the primary "layout editor" for the GPU-side particle system.
constant float3 GUIDE_POINTS[kGuideCount][kGuidePointCount] = {
    { float3(-77.8, 1.20, -89.8), float3(0.2, 1.00, -58.9), float3(-8.2, 0.80, -34.0), float3(-5.0, 0.50, -14.2), float3(-17.4, 0.30, 5.5), float3(-49.2, 0.20, 29.8) },
    { float3(-80.3, 1.30, -83.9), float3(-6.1, 1.10, -56.4), float3(-15.5, 0.90, -34.9), float3(-12.0, 0.60, -15.2), float3(-29.1, 0.40, 5.1), float3(-71.2, 0.30, 29.8) },
    { float3(-48.3, 1.10, -90.0), float3(7.2, 0.90, -61.4), float3(-0.5, 0.70, -33.7), float3(2.0, 0.40, -15.0), float3(-8.0, 0.30, 5.0), float3(-22.1, 0.20, 29.8) },
    { float3(84.3, 1.00, -73.5), float3(22.0, 0.80, -50.0), float3(4.4, 0.60, -34.0), float3(7.9, 0.40, -13.5), float3(1.4, 0.30, 26.1), float3(43.1, 0.20, 29.8) },
    { float3(84.3, 1.10, -66.4), float3(30.0, 0.90, -50.0), float3(9.8, 0.70, -32.6), float3(14.0, 0.50, -11.7), float3(11.0, 0.40, 23.9), float3(56.4, 0.30, 25.4) },
    { float3(84.8, 1.20, -59.1), float3(38.0, 1.00, -50.0), float3(14.3, 0.80, -31.0), float3(22.0, 0.60, -6.7), float3(19.6, 0.50, 20.7), float3(70.0, 0.40, 20.0) },
    { float3(-80.3, 1.40, -63.7), float3(-32.5, 1.20, -53.7), float3(-52.0, 1.00, -34.7), float3(-36.1, 0.70, -17.2), float3(-51.4, 0.50, 1.9), float3(-80.3, 0.40, 12.1) }
};

// --- The Spline Engine: Catmull-Rom Cubic Hermite Interpolation ---
// Generates a C1-continuous 3D path by interpolating between four control points.
// Unlike simple linear interpolation (Lerp), which produces jagged "elbows" at every
// node, this spline ensures smooth, organic curves by utilizing the tangent vectors
// derived from neighboring control points.
//
// 1. The Catmull-Rom Formulation:
//    This implementation solves the cubic polynomial equation for a parameter t (progress)
//    where 0 <= t <= 1. Given the control points (prev, start, end, next), the
//    position f(t) is computed as:
//    f(t) = 0.5 * ( (2*start) + (-prev + end)*t + (2*prev - 5*start + 4*end - next)*t^2 + (-prev + 3*start - 3*end + next)*t^3 )
//
// 2. Continuous Curvature:
//    By considering the previous and next points, the curve arrives at 'startPoint'
//    and leaves 'endPoint' with a slope tangent to the vector formed by the neighboring nodes.
//    This effectively "bends" the curve through the control points without needing
//    explicit tangent handles, making it ideal for procedural camera movement,
//    organic motion guides, and fluid pathing.
//
// 3. Performance Optimization:
//    The function pre-caches 'progressSquared' and 'progressCubed' to minimize redundant
//    multiplication operations during the polynomial expansion.
static float3 catmullRom(float3 previousPoint, float3 startPoint, float3 endPoint, float3 nextPoint, float progress)
{
    // Cache powers of progress to minimize redundant multiplications within the polynomial expansion
    float progressSquared = progress * progress;
    float progressCubed = progressSquared * progress;
    
    // Evaluate the cubic polynomial
    return 0.5 * ((2.0 * startPoint)
                  + (-previousPoint + endPoint) * progress
                  + (2.0 * previousPoint - 5.0 * startPoint + 4.0 * endPoint - nextPoint) * progressSquared
                  + (-previousPoint + 3.0 * startPoint - 3.0 * endPoint + nextPoint) * progressCubed);
}

// --- Spline Mapping Engine: Guide Curve Sampling ---
// Converts a normalized time parameter (0.0 to 1.0) into a specific 3D coordinate
// along one of the predefined guide curves.
//
// Logic Flow:
// 1. Time Mapping: Transforms the linear input time into a floating-point index
//    covering the entire length of the guide point array.
// 2. Segment Selection: Identifies the two central points (base and next) that
//    define the current segment, alongside the two necessary neighbor points
//    (previous and next-next) required by the Catmull-Rom spline formula.
// 3. Spline Evaluation: Passes the four relevant points to the Catmull-Rom solver
//    to compute the exact cubic-interpolated position.
//
// Parameters:
// - guideIndex:     The specific curve index to sample from the collection.
// - normalizedTime: The input time parameter (0.0 to 1.0), where 0.0 is the start
//                   and 1.0 is the end of the spline.
static float3 guidePoint(int guideIndex, float normalizedTime)
{
    // The last segment index where we can still draw a curve between two points.
    // We subtract 2 because the spline requires a segment [i, i+1] and we must
    // avoid indexing out of bounds when looking at previous/next points.
    constexpr int lastValidSegmentIndex = int(kGuidePointCount) - 2;
    
    // Map the 0-1 time input to the total length of the guide point array.
    float totalIndex = saturate(normalizedTime) * float(kGuidePointCount - 1);
    
    // Identify which segment we are in (the integer part) and
    // the progress within that segment (the fractional part).
    int segmentBaseIndex = min(int(floor(totalIndex)), lastValidSegmentIndex);
    float segmentProgress = totalIndex - float(segmentBaseIndex);
    
    // Determine the indices for the four points needed for the Catmull-Rom
    // spline calculation. We clamp to array boundaries to prevent memory access
    // errors at the start and end of the path.
    int previousPointIndex = max(segmentBaseIndex - 1, 0);
    int nextPointIndex     = min(segmentBaseIndex + 2, int(kGuidePointCount) - 1);
    
    // Evaluate the cubic spline position
    return catmullRom(
                      GUIDE_POINTS[guideIndex][previousPointIndex],
                      GUIDE_POINTS[guideIndex][segmentBaseIndex],
                      GUIDE_POINTS[guideIndex][segmentBaseIndex + 1],
                      GUIDE_POINTS[guideIndex][nextPointIndex],
                      segmentProgress
                      );
}

// MARK: - Fiber Kinematics
// The Fiber Path engine: Takes a base curve position and applies procedural
// dynamics to create the signature "ribbon" movement. This function computes
// the final world-space coordinate by layering three specific motion types:
//
// 1. Tangent-Aligned Lateral Sway:
//    Calculates the curve tangent to determine the XZ-plane normal, then offsets
//    the point sideways. This creates the organic drift as strands move through
//    space, ensuring they do not look like static, rigid tubes.
//
// 2. Height Variation (Y-axis):
//    Applies a vertical offset based on the instance's unique baseline. This
//    allows ribbons to be stacked at different heights relative to the center
//    guide curve.
//
// 3. Harmonic Pulsing (HeightWiggle/Bow):
//    Injects a secondary vertical wave (sinusoidal) that peaks in the middle of
//    the path, giving the ribbons a sense of buoyancy and weight.
static float3 fiberPoint(constant StreakInstance& fiberInstance, float pathProgress)
{
    // Convert the floating-point guide index into a safe integer array coordinate.
    // We add 0.5 to perform nearest-neighbor rounding, ensuring we snap to the
    // intended curve index. The clamp function then acts as a safety barrier,
    // guaranteeing that the index never exceeds the bounds of the global guide
    // curve collection (kGuideCount - 1), preventing out-of-bounds memory access.
    int guideCurveIndex = clamp(int(fiberInstance.guideIndex + 0.5), 0, int(kGuideCount) - 1);
    
    // Sample the primary spline at the current progress to retrieve the baseline
    // 3D coordinate. This serves as the anchor point for all subsequent
    // procedural offsets (lateral sway, height variance, and wiggles).
    float3 basePosition = guidePoint(guideCurveIndex, pathProgress);
    
    // Look ahead along the curve by a fixed step to determine the path's direction.
    // We clamp the result to 1.0 to ensure we do not overstep the end of the spline.
    float lookAheadProgress = min(pathProgress + Path::tangentStep, 1.0);
    
    // Sample the guide curve at the future look-ahead time. This position represents
    // the "forward" point on the path, which is essential for calculating the
    // curve tangent and determining the lateral alignment of the fiber.
    float3 forwardPosition = guidePoint(guideCurveIndex, lookAheadProgress);
    
    // Derive the tangent vector by calculating the difference between the forward
    // look-ahead point and the current base position. We add a small epsilon
    // (1e-5) to the vector as a safety buffer to prevent normalization errors
    // in the event that the forward and base positions are identical, ensuring
    // we never attempt to normalize a zero-length vector.
    float3 curveTangent = normalize(forwardPosition - basePosition + float3(1e-5, 0.0, 0.0));
    
    // Create a vector perpendicular to the tangent specifically within the XZ plane.
    // By swapping the tangent's X and Z components and negating one, we perform a
    // 90-degree rotation to derive the normal vector. We explicitly set the Y
    // component to 0.0 to ensure the lateral offset remains strictly horizontal,
    // preventing the fiber's side-to-side sway from tilting vertically.
    float3 lateralDirection = normalize(float3(curveTangent.z, 0.0, -curveTangent.x));
    
    // --- Calculate Offsets ---
    
    // 1. Lateral (Side-to-Side) Offset
    // Determines the horizontal displacement for the fiber relative to its lane.
    
    // Calculates the current oscillation phase by blending the path progress with
    // the fiber instance's unique seed. This ensures that every fiber instance
    // follows the same frequency pattern while remaining spatially decorrelated
    // from its neighbors, preventing a rigid "stacking" appearance.
    float lateralWigglePhase = (pathProgress * Path::lateralWiggleFreq) + (fiberInstance.fiberSeed * Path::lateralWiggleSeedScale);
    
    // Computes the actual wiggle magnitude using a sine wave. The amplitude determines
    // the width of the sway, producing an organic side-to-side drift.
    float lateralWiggle = Path::lateralWiggleAmp * sin(lateralWigglePhase);
    
    // Combines the fiber's designated lane position (laneX) with the dynamic wiggle.
    // This establishes the final offset to be applied along the lateral axis.
    float totalLateralOffset = fiberInstance.laneX + lateralWiggle;
    
    // Apply lateral offset to our base position along the calculated XZ normal
    float3 finalPosition = basePosition + (lateralDirection * totalLateralOffset);
    
    // 2. Vertical (Y-axis) Offset
    // Calculates the three components of vertical positioning:
    // - Base Offset: Maps the instance's lane position relative to the global center.
    // - Bow Offset: Creates a structural arc that peaks at the center of the path.
    // - Wiggle: Adds organic buoyancy and high-frequency secondary movement.
    
    // Calculate the static Y-axis baseline by centering the fiber instance
    // relative to the global path center and applying the master height scale.
    float heightBaseOffset = (fiberInstance.baseY - Path::heightCenter) * Path::heightScale;
    
    // Create a smooth structural arc (bowing) across the path. By mapping the progress
    // to a sine wave range of 0 to PI, the offset ramps up and down, peaking
    // in the exact center of the movement path to provide a sense of volumetric lift.
    float heightBowOffset  = fiberInstance.bowY * sin(Math::pi * saturate(pathProgress));
    
    // Calculate the wiggle phase: mixes path progress with a unique fiber-specific
    // seed (scaled by Math::tau) to ensure that every fiber instance oscillates
    // with its own distinct phase offset, preventing synchronized, robotic motion.
    float heightWigglePhase = (pathProgress * Path::heightWiggleFreq) + (fiberInstance.fiberSeed * Math::tau);
    
    // Apply the amplitude to generate the final organic buoyancy oscillation.
    float heightWiggle = Path::heightWiggleAmp * sin(heightWigglePhase);
    
    // Apply vertical offset directly to the Y component
    finalPosition.y += heightBaseOffset + heightBowOffset + heightWiggle;
    
    return finalPosition;
}

// --- Depth of Field (DoF) Engine: Circle of Confusion (CoC) Calculation ---
// Determines the blur radius for a specific 3D point in world space.
// The CoC value represents the diameter of the blur disk; a value of 0.0 means the
// object is perfectly in focus, while higher values indicate increasing blur
// proportional to the distance from the focal plane.
//
// 1. Foreground Blur:
//    Calculates blur for objects closer to the camera than the focus plane.
//    Uses a safe distance floor to prevent the blur intensity from exploding as
//    objects approach the lens, which would otherwise cause sampling artifacts.
//
// 2. Background Blur:
//    Calculates blur for objects behind the focus plane. Uses a linear falloff
//    (farRampScale) to simulate the standard depth progression of real camera lenses.
//
// 3. Artistic Overrides & Safety Clamping:
//    Integrates secondary blur inputs (e.g., depth maps or artistic masks) and
//    enforces a hard maximum limit (cocMax) to keep the blur buffer stable and
//    prevent extreme over-blurring.
static float computeCircleOfConfusion(float3 worldPosition, constant Uniforms& uniforms, float additionalCoc)
{
    // Calculate the Euclidean distance from the camera position to the point in world space
    float distanceToCamera = length(uniforms.cameraPos.xyz - worldPosition);
    float circleOfConfusion;
    
    // Calculate blur based on whether the object is in front of or behind the focal plane
    if (distanceToCamera < uniforms.focusDist) {
        // Foreground: Objects between the camera and the focus plane
        // Determine the distance from the focus plane
        float distanceFromFocus = uniforms.focusDist - distanceToCamera;
        
        // Prevent division by zero or extreme blur by clamping the divisor to a near distance floor
        float safeDistanceFloor = max(distanceToCamera, Dof::nearDistFloor);
        
        // Calculate the CoC radius based on relative foreground distance
        circleOfConfusion = uniforms.cocScale * (distanceFromFocus / safeDistanceFloor);
    } else {
        // Background: Objects behind the focus plane
        // Determine how far past the focal plane the object resides
        float distancePastFocus = distanceToCamera - uniforms.focusDist;
        
        // Determine the far blur ramp based on focus distance and ramp scale
        float farBlurFalloff = uniforms.focusDist * Dof::farRampScale;
        
        // Calculate the CoC radius based on the background linear ramp
        circleOfConfusion = uniforms.cocScale * (distancePastFocus / farBlurFalloff);
    }
    
    // Apply any extra blur (e.g., artistic overrides) and clamp to the
    // maximum allowed blur radius (Dof::cocMax) to maintain visual consistency.
    return min(circleOfConfusion + additionalCoc, Dof::cocMax);
}

// MARK: - Background

struct BGVarying {
    float4 position [[position]];
    float2 uv;
};

vertex BGVarying backgroundVertex(uint vid [[vertex_id]])
{
    float2 pos = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    BGVarying out;
    out.position = float4(pos, 0.0, 1.0);
    out.uv = pos * 0.5 + 0.5;
    return out;
}

fragment float4 backgroundFragment(BGVarying in [[stage_in]])
{
    // Hazy glow band across the middle, strongest near the center.
    float band = exp(-pow((in.uv.y - Background::bandCenterY) * Background::bandSharpness, 2.0));
    float centerW = exp(-pow((in.uv.x - 0.5) * Background::centerSharpness, 2.0));
    float3 col = Background::darkColor
    + Background::bandColor * band
    * (Background::centerFloor + Background::centerGain * centerW)
    * Background::bandStrength;
    return float4(col, 1.0);
}

// MARK: - Fiber ribbons

struct RibbonVarying {
    float4 position [[position]];
    float2 uv;       // x: across ribbon [-1,1], y: along streak [0=tail, 1=head]
    float3 color;
    float  alpha;
    float  soft;     // 0 = in focus, 1 = fully defocused
};

// --- Ribbon Geometry Pipeline: Procedural Trail Generation ---
// Generates billboarded ribbon geometry for procedural motion streaks.
// This function transforms abstract streak instance data into screen-space quads
// by sampling guide curves and applying multi-layered alpha and depth effects.
//
// Logic Flow:
// 1. Topology Generation: Maps vertex IDs to ribbon segments and lateral offsets.
// 2. Curve Sampling: Uses the Spline Engine to derive positions along guide paths.
// 3. Billboarding: Orientates geometry to face the camera based on path tangents.
// 4. Alpha Composition: Applies a complex pipeline of distance, focus, and envelope
//    fading to ensure smooth, organic transparency.
vertex RibbonVarying ribbonVertex(uint vertexId [[vertex_id]],
                                  uint instanceId [[instance_id]],
                                  constant StreakInstance* streakInstances [[buffer(0)]],
                                  constant Uniforms& uniforms [[buffer(1)]],
                                  constant PassParams& passParams [[buffer(2)]])
{
    constant StreakInstance& streakInstance = streakInstances[instanceId];
    RibbonVarying vertexOutput;
    
    // Calculate the active span of the streak along the guide curve
    float streakTailProgress = max(streakInstance.headT - streakInstance.length, 0.0);
    float streakHeadProgress = min(streakInstance.headT, 1.0);
    
    // --- Degenerate Geometry Handling ---
    // If the streak is collapsed or too short, push the geometry to a clip-space
    // coordinate off-screen (behind the camera) to prevent rasterization artifacts.
    if (streakHeadProgress - streakTailProgress < Ribbon::degenerateSpan) {
        vertexOutput.position = float4(0.0, 0.0, 2.0, 1.0);
        vertexOutput.uv = 0.0;
        vertexOutput.color = 0.0;
        vertexOutput.alpha = 0.0;
        vertexOutput.soft = 0.0;
        return vertexOutput;
    }
    
    // --- Ribbon Topology & Mapping ---
    // Each pair of vertices (vertexId / 2) creates a segment.
    // The parity of vertexId determines the side (left/right) for extrusion.
    uint segmentIndex = vertexId >> 1;
    float ribbonSideMultiplier = (vertexId & 1) ? 1.0 : -1.0;
    
    // Map vertex index to 0.0-1.0 progress along the individual ribbon streak.
    float progressAlongStreak = float(segmentIndex) / float(kRibbonSamples - 1);
    
    // Map streak-local progress to the global guide curve coordinates.
    float absoluteCurveProgress = mix(streakTailProgress, streakHeadProgress, progressAlongStreak);
    
    // --- Geometry & Billboarding ---
    // Retrieve world-space positions. We sample slightly ahead to derive a
    // tangent vector, providing the orientation for the billboard.
    float3 centerPosition = fiberPoint(streakInstance, absoluteCurveProgress);
    float3 forwardPosition = fiberPoint(streakInstance, min(absoluteCurveProgress + Ribbon::tangentDt, 1.001));
    
    // Support mirrored reflection passes by flipping Y coordinates.
    centerPosition.y  *= passParams.mirror;
    forwardPosition.y *= passParams.mirror;
    
    // Calculate the billboard expansion vector.
    // We cross the curve tangent with the camera direction to create an
    // "outward" facing normal vector.
    float3 curveTangent = normalize(forwardPosition - centerPosition);
    float3 directionToCamera = normalize(uniforms.cameraPos.xyz - centerPosition);
    float3 billboardNormalCross = cross(curveTangent, directionToCamera);
    float billboardNormalLength = length(billboardNormalCross);
    
    // Fallback: If tangent is parallel to camera direction, use camera right vector
    // to prevent cross-product collapse.
    float3 expansionDirection = (billboardNormalLength < 1e-3) ? uniforms.cameraRight.xyz : billboardNormalCross / billboardNormalLength;
    
    // Fade geometry that is edge-on to the camera to prevent "flat" artifacting.
    float cameraFacingFade = smoothstep(Ribbon::axisFadeStart, Ribbon::axisFadeEnd, billboardNormalLength);
    
    // --- Width & Depth of Field ---
    float circleOfConfusion = computeCircleOfConfusion(centerPosition, uniforms, passParams.extraCoc);
    
    // Apply width tapering: thinner at the tail, full width at the head.
    float thicknessTaper = mix(Ribbon::tailTaperMin, 1.0, smoothstep(0.0, Ribbon::tailTaperSpan, progressAlongStreak));
    
    // Final vertex width combines base instance width with defocus-based expansion.
    float vertexHalfWidth = streakInstance.width * thicknessTaper + circleOfConfusion * Ribbon::cocWidthGain;
    
    // Extrude vertex along the expansion vector.
    float3 offsetWorldPosition = centerPosition + expansionDirection * (ribbonSideMultiplier * vertexHalfWidth);
    vertexOutput.position = uniforms.viewProj * float4(offsetWorldPosition, 1.0);
    vertexOutput.uv = float2(ribbonSideMultiplier, progressAlongStreak);
    vertexOutput.color = streakInstance.color.rgb;
    
    // --- Alpha & Fading Logic ---
    // Composite multiple fading factors for an organic look:
    
    // 1. Defocus Fade: Thinner/dimmer when out of focus.
    float defocusFade = 1.0 / (1.0 + circleOfConfusion * Ribbon::focusFadeGain);
    
    // 2. Depth Dimming: Dims based on progress along the curve.
    float depthDimming = mix(Ribbon::depthDimFloor, 1.0, smoothstep(0.0, Ribbon::depthDimSpan, absoluteCurveProgress));
    
    // 3. Path Envelope: Smooth fade-in and fade-out at the very tips of the guide path.
    float pathEnvelopeFade = smoothstep(0.0, Ribbon::envelopeFadeIn, absoluteCurveProgress)
                           * (1.0 - smoothstep(Ribbon::envelopeFadeOutStart, 1.0, absoluteCurveProgress));
    
    // 4. Edge Feathering: Softens the literal ends of the ribbon (like cut tape).
    float edgeSoftness = saturate(circleOfConfusion * Ribbon::softGain);
    float endFeatherFade = smoothstep(0.0, Ribbon::featherBase + Ribbon::featherSoftGain * edgeSoftness, progressAlongStreak)
                         * (1.0 - smoothstep(Ribbon::featherHeadBase - Ribbon::featherHeadSoftGain * edgeSoftness, 1.0, progressAlongStreak));
    
    // Final Alpha Calculation
    vertexOutput.alpha = streakInstance.color.a * passParams.alphaScale * defocusFade * depthDimming
                       * pathEnvelopeFade * endFeatherFade * cameraFacingFade * uniforms.globalAlpha;
    
    // Reflection-specific height fade: reflections dim as they get deeper.
    if (passParams.mirror < 0.0) {
        vertexOutput.alpha *= exp(-fabs(centerPosition.y) * Ribbon::reflectionHeightFade);
    }
    
    vertexOutput.soft = edgeSoftness;
    
    return vertexOutput;
}

// --- Ribbon Fragment Shading: Optical Falloff & Thermal Emission ---
// Computes the final pixel color for ribbon segments. This shader implements
// a dual-pass optical simulation: one for the cross-sectional emissive profile
// (transverse) and another for the length-wise light energy distribution (longitudinal).
//
// Logic Flow:
// 1. Transverse Profile: Creates a soft, emissive filament look using a dual-layered
//    Gaussian core and halo, masked by a parabola to ensure zero-opacity edges.
// 2. Longitudinal Profile: Simulates a "burning" head effect. The streak intensity
//    ramps up toward the head, with a heat-based tinting shift.
// 3. Color Compositing: Blends the structural intensity with the instance color,
//    applying final global intensity and alpha compositing.
fragment float4 ribbonFragment(RibbonVarying fragmentInput [[stage_in]])
{
    // uv.x ranges from -1.0 to 1.0 across the width of the ribbon.
    // Squaring it creates a 0.0 to 1.0 curve representing the radial distance
    // from the center line, used for Gaussian falloff calculations.
    float distanceFromCenterSq = fragmentInput.uv.x * fragmentInput.uv.x;
    
    // --- Transverse Profile (Width-wise brightness) ---
    
    // Choose between a sharp focus core or a spread-out defocused core
    // based on the fragment's softness (which is derived from CoC).
    float coreSharpness = mix(Ribbon::coreSharpFocus, Ribbon::coreSharpSoft, fragmentInput.soft);
    float coreIntensity = exp(-distanceFromCenterSq * coreSharpness);
    
    // Calculate a wider, fainter glow surrounding the core to simulate lens bloom/halos.
    float haloIntensity = Ribbon::haloGain * exp(-distanceFromCenterSq * Ribbon::haloSharp);
    
    // Combine core and halo. We multiply by an inverted parabola (1.0 - x^2) to ensure
    // the brightness smoothly reaches absolute zero at the physical geometry edges,
    // providing a clean, anti-aliased wrap-around.
    float edgeFade = saturate(1.0 - distanceFromCenterSq);
    float transverseIntensity = (coreIntensity + haloIntensity) * edgeFade;
    
    
    // --- Longitudinal Profile (Length-wise brightness) ---
    
    // uv.y ranges from 0.0 (tail) to 1.0 (head).
    float progressAlongStreak = fragmentInput.uv.y;
    
    // Brightness ramps up quadratically toward the head, creating a trailing fade effect.
    float brightnessRamp = Ribbon::rampFloor + Ribbon::rampGain * (progressAlongStreak * progressAlongStreak);
    
    // The very tip of the head burns brightly. We reduce this "burn" effect
    // if the ribbon is highly out of focus (soft) to prevent visual noise.
    float headBurnMask = smoothstep(Ribbon::hotStart, 1.0, progressAlongStreak);
    float headBurnIntensity = headBurnMask * coreIntensity * (1.0 - fragmentInput.soft * Ribbon::hotSoftLoss);
    
    
    // --- Color & Compositing ---
    
    // Determine the target tint for the head of the streak.
    float3 hotTintTarget = Ribbon::hotTint * max(fragmentInput.color, Ribbon::hotTintFloor);
    
    // Shift the base color toward the hot tint target based on the burn intensity.
    // This makes the "tip" of the ribbon appear hotter than the tail.
    float3 blendedColor = mix(fragmentInput.color,
                              hotTintTarget,
                              headBurnIntensity * Ribbon::hotMixGain);
    
    // Composite the cross-section shape, the length-wise ramp, the instance color,
    // and the alpha. We multiply by Ribbon::intensity to feed the HDR bloom pipeline.
    float3 finalRGB = blendedColor * transverseIntensity * brightnessRamp * fragmentInput.alpha * Ribbon::intensity;
    
    // Output 1.0 for the fragment alpha, assuming the pipeline state is configured
    // for additive or premultiplied alpha blending.
    return float4(finalRGB, 1.0);
}

// MARK: - Particles

struct ParticleVarying {
    float4 position [[position]];
    float2 corner;
    float3 color;
    float  alpha;
    float  soft;
};

// --- Geometry Topology: Screen-Space Quad Anchors ---
// Defines the vertex positions for a standard screen-aligned quad, forming
// two back-to-back triangles that cover the entire viewport.
//
// The coordinate space uses Normalized Device Coordinates (NDC):
// - (-1.0, -1.0): Bottom-Left
// - ( 1.0, -1.0): Bottom-Right
// - (-1.0,  1.0): Top-Left
// - ( 1.0,  1.0): Top-Right
//
// This sequence constructs the quad using two triangles:
// 1. (Bottom-Left, Bottom-Right, Top-Left)
// 2. (Bottom-Right, Top-Right, Top-Left)
//
// This vertex ordering creates a CCW (Counter-Clockwise) triangle sequence,
// ensuring correct face culling and rasterization across the GPU frame buffer.
constant float2 quadCorners[6] = {
    float2(-1.0, -1.0), float2(1.0, -1.0), float2(-1.0, 1.0),
    float2( 1.0, -1.0), float2(1.0,  1.0), float2(-1.0, 1.0),
};

// --- Particle Pipeline: Sparkle & Bokeh System ---
// Generates a cloud of emissive particles (sparkles) that trail behind ribbon streaks.
// This shader handles the procedural distribution, billboarding, and optical animation
// of individual particles based on the underlying streak geometry.
//
// Logic Flow:
// 1. Identity Mapping: Decouples global instance IDs into specific streak assignments.
// 2. Procedural Scattering: Uses seed-based hashing to randomize particle size,
//    position, and twinkle rate, ensuring no two particles look identical.
// 3. Optical Billboarding: Scales particle size based on the depth-of-field (CoC)
//    and extrudes a screen-facing quad for each particle.
// 4. Temporal Animation: Implements time-dependent twinkling and distance-based
//    alpha fading to simulate realistic light emission.
vertex ParticleVarying particleVertex(uint vertexId [[vertex_id]],
                                      uint instanceId [[instance_id]],
                                      constant StreakInstance* streakInstances [[buffer(0)]],
                                      constant Uniforms& uniforms [[buffer(1)]],
                                      constant PassParams& passParams [[buffer(2)]])
{
    // A single draw call handles all particles; we derive which streak this particle belongs to,
    // and its local index within that streak, from the global instanceId.
    uint streakIndex = instanceId / kParticlesPerStreak;
    uint localParticleIndex = instanceId % kParticlesPerStreak;
    constant StreakInstance& streakInstance = streakInstances[streakIndex];
    ParticleVarying vertexOutput;
    
    // Generate pseudo-random values for this specific particle based on its unique identity.
    // The seeds use strides to ensure different properties (pos, scatter, size) don't correlate.
    float particleSeed = streakInstance.seed * Sparkle::seedStride + float(localParticleIndex) * Sparkle::indexStride;
    float randomPositionOffset = hash1(particleSeed + 1.1);
    float randomScatterX       = hash1(particleSeed + 2.2);
    float randomScatterY       = hash1(particleSeed + 3.3);
    float randomSizeModifier   = hash1(particleSeed + 4.4);
    float randomTwinkleSpeed   = hash1(particleSeed + 5.5);
    
    // --- Position Along the Streak ---
    
    // Distribute the particle randomly along the visible length of the streak.
    float particleCurveProgress = streakInstance.headT - (randomPositionOffset * streakInstance.length);
    float streakTailProgress = max(streakInstance.headT - streakInstance.length, 0.0);
    float streakHeadProgress = min(streakInstance.headT, 1.0);
    
    // If the particle happens to spawn completely off the streak (clipped),
    // push it to a coordinate off-screen (behind the camera) to discard it.
    if (particleCurveProgress < streakTailProgress || particleCurveProgress > streakHeadProgress) {
        vertexOutput.position = float4(0.0, 0.0, 2.0, 1.0);
        vertexOutput.corner = 0.0;
        vertexOutput.color = 0.0;
        vertexOutput.alpha = 0.0;
        vertexOutput.soft = 0.0;
        return vertexOutput;
    }
    
    // --- Geometry & Billboarding ---
    
    // Find the exact 3D coordinate on the main streak curve (Spline Engine).
    float3 centerPosition = fiberPoint(streakInstance, particleCurveProgress);
    
    // Scatter the particle outward so it forms a volume around the streak.
    centerPosition.x += (randomScatterX - 0.5) * Sparkle::scatterAmp;
    centerPosition.y += (randomScatterY - 0.5) * Sparkle::scatterAmp;
    
    // Handle Y-axis flipping for mirrored reflections.
    centerPosition.y *= passParams.mirror;
    
    // Calculate optical blur to expand the particle geometry if it's out of focus.
    // This allows the particle to appear as a larger "bokeh" disk when blurred.
    float circleOfConfusion = computeCircleOfConfusion(centerPosition, uniforms, passParams.extraCoc);
    float particleRadius = mix(Sparkle::sizeMin, Sparkle::sizeMax, randomSizeModifier) + (circleOfConfusion * Sparkle::cocSizeGain);
    
    // Extrude the vertex outward to form a 2D camera-facing quad (billboard).
    // We use the camera's Right and Up vectors to keep the quad flat against the lens.
    float2 cornerMultiplier = quadCorners[vertexId];
    float3 billboardWorldPosition = centerPosition
           + (uniforms.cameraRight.xyz * cornerMultiplier.x
           + uniforms.cameraUp.xyz * cornerMultiplier.y) * particleRadius;
    
    vertexOutput.position = uniforms.viewProj * float4(billboardWorldPosition, 1.0);
    vertexOutput.corner = cornerMultiplier;
    
    // --- Alpha & Animation ---
    
    // Calculate the pulsating "twinkle" effect using a time-offset sine wave.
    float twinkleFrequency = mix(Sparkle::twinkleFreqMin, Sparkle::twinkleFreqMax, randomTwinkleSpeed);
    float twinklePhase = (uniforms.time * twinkleFrequency) + (randomScatterX * Math::tau);
    float twinkleIntensity = Sparkle::twinkleFloor + Sparkle::twinkleAmp * sin(twinklePhase);
    
    // Fade out particles aggressively as they get out of focus (bokeh dims as it expands).
    float defocusDenominator = 1.0 + circleOfConfusion * Sparkle::focusFadeGain;
    float defocusFade = 1.0 / (defocusDenominator * defocusDenominator);
    
    // Composite final alpha: Combine timing, defocus, and global transparency settings.
    vertexOutput.alpha = passParams.alphaScale * twinkleIntensity * defocusFade * uniforms.globalAlpha;
    
    // Additional dimming for planar reflections so they don't overpower the scene.
    if (passParams.mirror < 0.0) {
        vertexOutput.alpha *= exp(-fabs(centerPosition.y) * Sparkle::reflectionHeightFade) * Sparkle::reflectionDim;
    }
    
    // Tint the particles toward pure white to simulate heat, inheriting the base streak color.
    vertexOutput.color = mix(streakInstance.color.rgb, Sparkle::whiteTint, Sparkle::whiteMix) * streakInstance.color.a;
    vertexOutput.soft = saturate(circleOfConfusion);
    
    return vertexOutput;
}

// --- Particle Fragment Shading: Optical Bokeh System ---
// Computes the visual representation of individual particles (sparkles/bokeh).
// This shader treats particles as dynamic optical elements that morph between
// sharp emissive points and soft, defocused bokeh disks based on camera depth.
//
// Logic Flow:
// 1. Radial Sampling: Determines distance from the particle center using the
//    quad's local coordinates.
// 2. Profile Selection: Calculates two distinct lighting models:
//    - Sharp Profile: High-frequency Gaussian falloff for in-focus particles.
//    - Bokeh Profile: A smoothed disk shape for out-of-focus (soft) particles.
// 3. Depth-Aware Blending: Smoothly interpolates between the sharp and bokeh
//    profiles using the 'soft' parameter (derived from the Circle of Confusion).
// 4. Intensity Composition: Applies global intensity multipliers and ensures
//    clean edge falloff via parabolic clamping.
fragment float4 particleFragment(ParticleVarying fragmentInput [[stage_in]])
{
    // The 'corner' vector ranges from -1.0 to 1.0 across both axes of the particle quad.
    // We calculate the squared radial distance from the center (dot product) to
    // avoid an expensive square root operation until necessary.
    float radiusSquared = dot(fragmentInput.corner, fragmentInput.corner);
    float linearRadius = sqrt(radiusSquared);
    
    // --- Profile 1: In-Focus (Sharp Gaussian Glow) ---
    // A steep exponential falloff creating a bright, tight point of light at the center.
    // This provides the "star" or "sparkle" appearance when a particle is in focus.
    float sharpCoreIntensity = exp(-radiusSquared * Sparkle::coreSharp) * Sparkle::coreGain;
    
    // --- Profile 2: Out-of-Focus (Flat Bokeh Disk) ---
    // A solid disk that creates the classic bokeh round circle appearance.
    // We use a smoothstep to transition the edge from sharp to soft,
    // allowing the bokeh to look more realistic as it becomes more defocused.
    float bokehEdgeSoftness = mix(Sparkle::diskEdgeSharp, Sparkle::diskEdgeSoft, fragmentInput.soft);
    float bokehDiskIntensity = smoothstep(1.0, bokehEdgeSoftness, linearRadius) * Sparkle::diskGain;
    
    // --- Blend & Composition ---
    // Morph between the sharp core and the flat bokeh disk based on the
    // fragment's 'softness' (CoC value).
    // We multiply by an inverted parabola (1.0 - radiusSquared) to ensure the
    // brightness smoothly hits absolute zero at the physical edges of the quad,
    // preventing harsh square-edge artifacts.
    float boundaryFade = saturate(1.0 - radiusSquared);
    float combinedShapeIntensity = mix(sharpCoreIntensity, bokehDiskIntensity, fragmentInput.soft) * boundaryFade;
    
    // Composite the color, procedural shape intensity, animated alpha, and
    // global artist intensity settings to create the final HDR fragment color.
    float3 finalRGB = fragmentInput.color * combinedShapeIntensity * fragmentInput.alpha * Sparkle::intensity;
    
    // Returns the final RGBA color. We assume the render pipeline is configured
    // for additive or premultiplied alpha blending (alpha is set to 1.0).
    return float4(finalRGB, 1.0);
}

// MARK: - Post-processing: bloom + composite
// The scene renders into an HDR texture, its shining parts are extracted and
// Gaussian-blurred at half resolution, then composited back with exposure,
// saturation, and an ACES filmic tonemap.

struct FSOut {
    float4 position [[position]];
    float2 uv;
};

// --- Full-Screen Triangle Pipeline: Vertex Generation ---
// Generates a single, full-screen triangle covering the entire viewport using the
// "Big Triangle" optimization. This technique avoids the need for an index buffer
// or explicit vertex buffer data by procedurally calculating the three vertices
// required to span the entire -1.0 to 1.0 NDC space.
//
// Efficiency Note: This is a highly efficient way to trigger post-processing
// passes (blur, bloom, tonemapping) because it maximizes rasterizer utilization
// and minimizes input assembly overhead.
vertex FSOut fullscreenVertex(uint vid [[vertex_id]])
{
    // Generate vertex positions procedurally based on the vertex ID:
    // Vertices: (-1, -1), (3, -1), (-1, 3).
    // This triangle forms a bounds that fully encompasses the clip-space quad.
    float2 pos = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    
    FSOut out;
    out.position = float4(pos, 0.0, 1.0);
    
    // Map vertex positions to normalized UV coordinates (0.0 to 1.0).
    // Note: Because the triangle extends past the viewport, these UVs will
    // effectively map the full screen; clamping or wrapping modes on the
    // receiving texture sampler should be set to handle out-of-range coordinates.
    out.uv = float2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    
    return out;
}

// --- Bloom Prefilter: HDR Highlight Extraction ---
// Isolates high-luminance regions from the main scene buffer to populate the
// bloom chain. This shader performs a downsample (4-tap box filter) and applies
// a "soft-knee" threshold, ensuring that only significant HDR highlights bleed
// into the bloom effect, preventing low-intensity areas from creating unwanted glow.
//
// Logic Flow:
// 1. 4-Tap Downsampling: Smooths the input image to reduce aliasing before
//    highlight extraction.
// 2. Luminance Calculation: Uses perceived brightness (Luma) weights to determine
//    which pixels are "bright" regardless of their hue.
// 3. Soft-Knee Thresholding: Uses a smoothstep transition between kneeStart and
//    kneeEnd to provide a gradual cutoff, avoiding harsh pixelation in the bloom.
fragment float4 bloomPrefilter(FSOut fragmentInput [[stage_in]],
                              texture2d<float> sourceTexture [[texture(0)]])
{
    // Ensure bilinear filtering is enabled for smooth downsampling.
    // Address clamping prevents artifacts at the frame edges.
    constexpr sampler bilinearClampSampler(filter::linear, address::clamp_to_edge);
    
    // Calculate the size of a single texel to derive accurate offsets
    // for the 4-tap filter.
    float2 texelSize = 1.0 / float2(sourceTexture.get_width(), sourceTexture.get_height());
    
    // Define the four diagonal offset vectors for a 4-tap box filter.
    // This provides a standard downsample pattern (averaging 4 surrounding pixels).
    float2 offsetTopLeft     = texelSize * float2(-Bloom::tapOffset, -Bloom::tapOffset);
    float2 offsetTopRight    = texelSize * float2( Bloom::tapOffset, -Bloom::tapOffset);
    float2 offsetBottomLeft  = texelSize * float2(-Bloom::tapOffset,  Bloom::tapOffset);
    float2 offsetBottomRight = texelSize * float2( Bloom::tapOffset,  Bloom::tapOffset);
    
    // Sample the four neighboring pixels and accumulate their colors.
    float3 accumulatedColor = sourceTexture.sample(bilinearClampSampler, fragmentInput.uv + offsetTopLeft).rgb
                            + sourceTexture.sample(bilinearClampSampler, fragmentInput.uv + offsetTopRight).rgb
                            + sourceTexture.sample(bilinearClampSampler, fragmentInput.uv + offsetBottomLeft).rgb
                            + sourceTexture.sample(bilinearClampSampler, fragmentInput.uv + offsetBottomRight).rgb;
    
    // Normalize by the box filter average factor to finalize the downsampled color.
    float3 averagedColor = accumulatedColor * Bloom::boxAverage;
    
    // --- Highlight Selection ---
    
    // Calculate perceived luminance using standard Luma weights.
    // This mimics human eye sensitivity, ensuring brighter-looking colors
    // are weighted more heavily than purely saturated or dark colors.
    float pixelLuminance = dot(averagedColor, Bloom::lumaWeights);
    
    // Soft-knee thresholding: Use smoothstep to define the intensity range
    // that should contribute to the bloom. Pixels below kneeStart are discarded;
    // pixels above kneeEnd pass through fully.
    float highlightSelectionMask = smoothstep(Bloom::kneeStart, Bloom::kneeEnd, pixelLuminance);
    
    // Output the averaged color multiplied by the highlight mask.
    // Non-highlight areas are zeroed out (black), effectively discarding
    // them from the subsequent bloom blur passes.
    return float4(averagedColor * highlightSelectionMask, 1.0);
}

// --- Gaussian Blur: Separable 9-Tap Kernel ---
// Performs a single-pass 1D Gaussian blur in a specified direction.
// This function utilizes a separable kernel approach, allowing for high-performance
// blurs by executing two 1D passes (one horizontal, one vertical) rather than
// a computationally expensive 2D convolution.
//
// Logic Flow:
// 1. Center Sampling: Samples the target pixel directly (weight 0).
// 2. Symmetric Accumulation: Iterates through 4 offsets in both positive and
//    negative directions along the provided blur vector (creating a 9-tap footprint).
// 3. Kernel Weighting: Applies pre-computed Gaussian distribution weights
//    (Bloom::gauss) to ensure a smooth, noise-free blur profile.
static float3 gaussianBlur(texture2d<float> sourceTexture,
                          sampler textureSampler,
                          float2 centerUV,
                          float2 blurStepDirection)
{
    // Start by sampling the center pixel anchored at the base Gaussian weight.
    float3 accumulatedColor = sourceTexture.sample(textureSampler, centerUV).rgb * Bloom::gauss[0];
    
    // Accumulate the 4 pairs of symmetrical surrounding samples (creating a 9-tap total filter).
    // The loop iterates outwards from the center pixel.
    for (int tapIndex = 1; tapIndex < 5; tapIndex++) {
        // Scale the step direction by the current tap index to traverse the blur radius.
        float2 sampleOffset = blurStepDirection * float(tapIndex);
        
        // Sample symmetrically in both directions along the blur axis to ensure
        // the kernel remains centered on the target pixel.
        accumulatedColor += sourceTexture.sample(textureSampler, centerUV + sampleOffset).rgb * Bloom::gauss[tapIndex];
        accumulatedColor += sourceTexture.sample(textureSampler, centerUV - sampleOffset).rgb * Bloom::gauss[tapIndex];
    }
    
    // Return the final accumulated color result of the 9-tap kernel convolution.
    return accumulatedColor;
}

// --- Bloom Pipeline: Horizontal Gaussian Blur Pass ---
// Performs the horizontal component of the separable Gaussian blur.
// This is the first pass of the 2D blur convolution. By separating the blur
// into horizontal and vertical passes, we reduce the computational complexity
// from O(N^2) to O(N), allowing for high-quality, large-radius blurs
// at a fraction of the performance cost.
//
// Logic Flow:
// 1. Setup: Configures the sampler to clamp at edges to prevent sampling artifacts.
// 2. Step Calculation: Determines the step increment in normalized UV space based
//    on the texture width and user-defined step density.
// 3. Execution: Invokes the Gaussian blur kernel along the X-axis.
fragment float4 bloomBlurHorizontal(FSOut fragmentInput [[stage_in]],
                                    texture2d<float> sourceTexture [[texture(0)]])
{
    // Use bilinear sampling with clamping to ensure smooth gradients
    // and correct edge behavior at texture boundaries.
    constexpr sampler bilinearClampSampler(filter::linear, address::clamp_to_edge);
    
    // Calculate the horizontal texel offset size based on the texture's width.
    // This scales the blur radius relative to the resolution.
    float horizontalStepX = Bloom::blurStepTexels / float(sourceTexture.get_width());
    float2 horizontalBlurStep = float2(horizontalStepX, 0.0);
    
    // Execute the Gaussian blur along the horizontal axis.
    // The result is an intermediate blurred image stored in the render target.
    float3 blurredColor = gaussianBlur(sourceTexture,
                                       bilinearClampSampler,
                                       fragmentInput.uv,
                                       horizontalBlurStep);
    
    // Output the horizontally blurred color.
    return float4(blurredColor, 1.0);
}

// --- Bloom Pipeline: Vertical Gaussian Blur Pass ---
// Performs the vertical component of the separable Gaussian blur.
// This is the second and final pass of the 2D blur convolution. By applying
// the blur along the Y-axis after the horizontal pass, we complete the
// reconstruction of a full 2D Gaussian blur, ensuring the bloom effect is
// isotropic (uniform in all directions) while maintaining optimal performance.
//
// Logic Flow:
// 1. Setup: Configures the sampler to clamp at edges.
// 2. Step Calculation: Determines the step increment in normalized UV space based
//    on the texture height and user-defined step density.
// 3. Execution: Invokes the Gaussian blur kernel along the Y-axis.
fragment float4 bloomBlurVertical(FSOut fragmentInput [[stage_in]],
                                  texture2d<float> sourceTexture [[texture(0)]])
{
    // Use bilinear sampling with clamping to ensure smooth vertical gradients
    // and correct edge behavior at the top and bottom of the render target.
    constexpr sampler bilinearClampSampler(filter::linear, address::clamp_to_edge);
    
    // Calculate the vertical texel offset size based on the texture's height.
    // This scales the blur radius relative to the vertical resolution.
    float verticalStepY = Bloom::blurStepTexels / float(sourceTexture.get_height());
    float2 verticalBlurStep = float2(0.0, verticalStepY);
    
    // Execute the Gaussian blur along the vertical axis using the
    // previously filtered horizontal input.
    float3 blurredColor = gaussianBlur(sourceTexture,
                                       bilinearClampSampler,
                                       fragmentInput.uv,
                                       verticalBlurStep);
    
    // Output the fully convolved (horizontal + vertical) blurred color.
    return float4(blurredColor, 1.0);
}

// --- Tonemapping Engine: Narkowicz ACES Curve ---
// Implements the Stephen Narkowicz approximation of the ACES (Academy Color
// Encoding System) filmic tonemapping curve. This curve maps high-dynamic-range (HDR)
// input colors into a standard dynamic range (0.0 to 1.0) while simulating
// filmic "S-curve" contrast characteristics.
//
// Logic Flow:
// 1. Polynomial Evaluation: Calculates the numerator and denominator using
//    a rational quadratic equation ($ax^2 + bx / cx^2 + dx + e$).
// 2. Division: Performs the ratio to map the high-input range to the output range.
// 3. Clamping: Forces output values into the display-safe [0.0, 1.0] interval.
//
// Efficiency Note: This implementation avoids expensive transcendental functions
// (like pow or exp) in favor of simple arithmetic, making it ideal for
// per-pixel execution in a high-performance post-processing chain.
static float3 tonemapACES(float3 hdrColor)
{
    // The ACES approximation is a rational quadratic curve:
    // f(x) = (ax^2 + bx) / (cx^2 + dx + e)
    
    // Evaluate the numerator polynomial
    float3 curveNumerator = hdrColor * (Tonemap::a * hdrColor + Tonemap::b);
    
    // Evaluate the denominator polynomial
    float3 curveDenominator = hdrColor * (Tonemap::c * hdrColor + Tonemap::d) + Tonemap::e;
    
    // Evaluate the polynomial curve and clamp the final SDR output color
    // to the valid 0.0 - 1.0 range, ensuring no out-of-bounds pixels are
    // passed to the swapchain.
    return saturate(curveNumerator / curveDenominator);
}

// --- Composite Pipeline: HDR-to-SDR Final Pass ---
// The final stage of the rendering pipeline. This shader integrates the high-dynamic-range
// scene with the bloom glow, applies global color grading (saturation), adjusts exposure,
// and maps the resulting HDR values to a display-ready range using the ACES tonemapping curve.
//
// Logic Flow:
// 1. Bloom Compositing: Adds the blurred bloom texture to the scene texture using
//    an intensity multiplier to control the glow's presence.
// 2. Color Grading: Performs a saturation adjustment by interpolating between the
//    pixel's luminance (grayscale) and its original chromatic state.
// 3. Exposure Application: Multiplies the linear HDR values by the camera exposure
//    factor, shifting the brightness before the final mapping.
// 4. Tonemapping: Passes the finalized HDR values through the ACES filmic curve to
//    produce natural-looking, display-safe output.
fragment float4 compositeFragment(FSOut fragmentInput [[stage_in]],
                                texture2d<float> sceneTexture [[texture(0)]],
                                texture2d<float> bloomTexture [[texture(1)]],
                                constant Uniforms& uniforms [[buffer(1)]])
{
    // Use bilinear sampling for smooth interpolation during the composite pass.
    constexpr sampler bilinearClampSampler(filter::linear, address::clamp_to_edge);
    
    // Sample the raw High Dynamic Range (HDR) color values from the scene
    // and the pre-computed bloom (glow) buffer.
    float3 baseSceneColor = sceneTexture.sample(bilinearClampSampler, fragmentInput.uv).rgb;
    float3 blurredBloomColor = bloomTexture.sample(bilinearClampSampler, fragmentInput.uv).rgb;
    
    // Combine the base scene with the weighted bloom glow. This additive
    // accumulation brings out the emissive "glow" in bright areas.
    float3 accumulatedHdrColor = baseSceneColor + (blurredBloomColor * uniforms.bloomIntensity);
    
    // --- Color Grading: Saturation ---
    
    // Extract perceived brightness (Luminance) to use as a baseline for grayscale interpolation.
    float pixelLuminance = dot(accumulatedHdrColor, Bloom::lumaWeights);
    
    // Push the colors outward from the grayscale baseline based on the saturation uniform.
    // If saturation > 1.0, colors become more vivid; if 0.0, the scene is monochrome.
    float3 saturatedColor = mix(float3(pixelLuminance), accumulatedHdrColor, uniforms.saturation);
    
    // Guard against potential negative color values that might have occurred during processing.
    float3 cleanHdrColor = max(saturatedColor, 0.0);
    
    // --- Final Output Processing ---
    
    // Apply exposure: Scale the color values by the camera exposure setting.
    // This effectively controls the "brightness" of the HDR buffer before tonemapping.
    float3 exposedHdrColor = cleanHdrColor * uniforms.exposure;
    
    // Map the unbounded linear HDR values down to standard display space (0.0 to 1.0)
    // using the Narkowicz ACES approximation.
    float3 finalSdrColor = tonemapACES(exposedHdrColor);
    
    // Output the final Standard Dynamic Range (SDR) color.
    return float4(finalSdrColor, 1.0);
}
