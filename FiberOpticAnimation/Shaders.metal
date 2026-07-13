#include <metal_stdlib>
#include "ShaderTypes.h"   // Shared types + layout constants (single source
                           // of truth with the Swift side).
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
//
// Each fiber follows one of these explicit 3D curves (world space; first
// point = far in the distance, last point = past the camera). Edit these
// points to reshape the animation directly.
//   0–2: the main left flow (S-curve highway)
//   3–5: the right flow (circle/ellipse)
//   6:   lone far-left back strand

constant float3 GUIDE_POINTS[kGuideCount][kGuidePointCount] = {
    { float3(-77.8, 1.20, -89.8), float3(0.2, 1.00, -58.9), float3(-8.2, 0.80, -34.0), float3(-5.0, 0.50, -14.2), float3(-17.4, 0.30, 5.5), float3(-49.2, 0.20, 29.8) },
    { float3(-80.3, 1.30, -83.9), float3(-6.1, 1.10, -56.4), float3(-15.5, 0.90, -34.9), float3(-12.0, 0.60, -15.2), float3(-29.1, 0.40, 5.1), float3(-71.2, 0.30, 29.8) },
    { float3(-48.3, 1.10, -90.0), float3(7.2, 0.90, -61.4), float3(-0.5, 0.70, -33.7), float3(2.0, 0.40, -15.0), float3(-8.0, 0.30, 5.0), float3(-22.1, 0.20, 29.8) },
    { float3(84.3, 1.00, -73.5), float3(22.0, 0.80, -50.0), float3(4.4, 0.60, -34.0), float3(7.9, 0.40, -13.5), float3(1.4, 0.30, 26.1), float3(43.1, 0.20, 29.8) },
    { float3(84.3, 1.10, -66.4), float3(30.0, 0.90, -50.0), float3(9.8, 0.70, -32.6), float3(14.0, 0.50, -11.7), float3(11.0, 0.40, 23.9), float3(56.4, 0.30, 25.4) },
    { float3(84.8, 1.20, -59.1), float3(38.0, 1.00, -50.0), float3(14.3, 0.80, -31.0), float3(22.0, 0.60, -6.7), float3(19.6, 0.50, 20.7), float3(70.0, 0.40, 20.0) },
    { float3(-80.3, 1.40, -63.7), float3(-32.5, 1.20, -53.7), float3(-52.0, 1.00, -34.7), float3(-36.1, 0.70, -17.2), float3(-51.4, 0.50, 1.9), float3(-80.3, 0.40, 12.1) }
};

static float3 catmullRom(float3 previousPoint, float3 startPoint, float3 endPoint, float3 nextPoint, float progress)
{
    float progressSquared = progress * progress;
    float progressCubed = progressSquared * progress;

    return 0.5 * ((2.0 * startPoint)
                + (-previousPoint + endPoint) * progress
                + (2.0 * previousPoint - 5.0 * startPoint + 4.0 * endPoint - nextPoint) * progressSquared
                + (-previousPoint + 3.0 * startPoint - 3.0 * endPoint + nextPoint) * progressCubed);
}

static float3 guidePoint(int guideIndex, float normalizedTime)
{
    // The last segment index where we can still draw a curve between two points
    constexpr int lastValidSegmentIndex = int(kGuidePointCount) - 2;

    // Map the 0-1 time input to the total length of the guide point array
    float totalIndex = saturate(normalizedTime) * float(kGuidePointCount - 1);

    // Identify which segment we are in (the integer part) and
    // the progress within that segment (the fractional part)
    int segmentBaseIndex = min(int(floor(totalIndex)), lastValidSegmentIndex);
    float segmentProgress = totalIndex - float(segmentBaseIndex);

    // Determine the indices for the four points needed for the spline calculation
    int previousPointIndex = max(segmentBaseIndex - 1, 0);
    int nextPointIndex     = min(segmentBaseIndex + 2, int(kGuidePointCount) - 1);

    return catmullRom(
        GUIDE_POINTS[guideIndex][previousPointIndex],
        GUIDE_POINTS[guideIndex][segmentBaseIndex],
        GUIDE_POINTS[guideIndex][segmentBaseIndex + 1],
        GUIDE_POINTS[guideIndex][nextPointIndex],
        segmentProgress
    );
}

/// Fiber path: follows its guide curve with a lateral bundle offset (laneX),
/// height variation, and a light organic wiggle.
static float3 fiberPoint(constant StreakInstance& fiberInstance, float pathProgress)
{
    // Round to nearest integer and clamp to valid guide indices
    int guideCurveIndex = clamp(int(fiberInstance.guideIndex + 0.5), 0, int(kGuideCount) - 1);

    // Get the base position on the main guide curve
    float3 basePosition = guidePoint(guideCurveIndex, pathProgress);
    
    // Sample a point slightly ahead on the curve to figure out which way it is pointing
    float lookAheadProgress = min(pathProgress + Path::tangentStep, 1.0);
    float3 forwardPosition = guidePoint(guideCurveIndex, lookAheadProgress);

    // Calculate the forward direction vector (adding epsilon to prevent normalize(0,0,0) errors)
    float3 curveTangent = normalize(forwardPosition - basePosition + float3(1e-5, 0.0, 0.0));
    
    // Create a vector perpendicular to the tangent in the XZ plane (ignoring Y/Up)
    float3 lateralDirection = normalize(float3(curveTangent.z, 0.0, -curveTangent.x));

    // --- Calculate Offsets ---
    
    // 1. Lateral (Side-to-Side) Offset
    float lateralWigglePhase = (pathProgress * Path::lateralWiggleFreq) + (fiberInstance.fiberSeed * Path::lateralWiggleSeedScale);
    float lateralWiggle = Path::lateralWiggleAmp * sin(lateralWigglePhase);
    float totalLateralOffset = fiberInstance.laneX + lateralWiggle;

    // Apply lateral offset to our base position
    float3 finalPosition = basePosition + (lateralDirection * totalLateralOffset);

    // 2. Vertical (Y-axis) Offset
    float heightBaseOffset = (fiberInstance.baseY - Path::heightCenter) * Path::heightScale;
    float heightBowOffset  = fiberInstance.bowY * sin(Math::pi * saturate(pathProgress)); // Peaks in the middle of the path
    
    float heightWigglePhase = (pathProgress * Path::heightWiggleFreq) + (fiberInstance.fiberSeed * Math::tau);
    float heightWiggle = Path::heightWiggleAmp * sin(heightWigglePhase);

    // Apply vertical offset directly to the Y component
    finalPosition.y += heightBaseOffset + heightBowOffset + heightWiggle;

    return finalPosition;
}

/// Fake depth-of-field: circle of confusion grows away from the focus
/// distance. The response is asymmetric — the near side blows up fast as
/// strands rush past the lens, and the far side ramps steadily with depth so
/// the deep background melts into blur too (like the reference photo).
static float computeCircleOfConfusion(float3 worldPosition, constant Uniforms& uniforms, float additionalCoc)
{
    float distanceToCamera = length(uniforms.cameraPos.xyz - worldPosition);
    float circleOfConfusion;

    // Calculate blur based on whether the object is in front of or behind the focal plane
    if (distanceToCamera < uniforms.focusDist) {
        // Foreground (objects between the camera and the focus plane)
        float distanceFromFocus = uniforms.focusDist - distanceToCamera;
        float safeDistanceFloor = max(distanceToCamera, Dof::nearDistFloor);
        
        circleOfConfusion = uniforms.cocScale * (distanceFromFocus / safeDistanceFloor);
    } else {
        // Background (objects behind the focus plane)
        float distancePastFocus = distanceToCamera - uniforms.focusDist;
        float farBlurFalloff = uniforms.focusDist * Dof::farRampScale;
        
        circleOfConfusion = uniforms.cocScale * (distancePastFocus / farBlurFalloff);
    }

    // Apply any extra blur (e.g., artistic overrides) and clamp to the maximum allowed blur radius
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

vertex RibbonVarying ribbonVertex(uint vertexId [[vertex_id]],
                                  uint instanceId [[instance_id]],
                                  constant StreakInstance* streakInstances [[buffer(0)]],
                                  constant Uniforms& uniforms [[buffer(1)]],
                                  constant PassParams& passParams [[buffer(2)]])
{
    constant StreakInstance& streakInstance = streakInstances[instanceId];
    RibbonVarying vertexOutput;

    // Determine the start and end points of this specific streak along the main curve (0.0 to 1.0)
    float streakTailProgress = max(streakInstance.headT - streakInstance.length, 0.0);
    float streakHeadProgress = min(streakInstance.headT, 1.0);
    
    // If the streak is too short to be visible, collapse it to a point behind the camera
    if (streakHeadProgress - streakTailProgress < Ribbon::degenerateSpan) {
        vertexOutput.position = float4(0.0, 0.0, 2.0, 1.0);  // Clipped away by the GPU
        vertexOutput.uv = 0.0;
        vertexOutput.color = 0.0;
        vertexOutput.alpha = 0.0;
        vertexOutput.soft = 0.0;
        return vertexOutput;
    }

    // --- Ribbon Topology & Mapping ---
    
    // Every two vertices make up a left/right pair of a segment
    uint segmentIndex = vertexId >> 1;
    float ribbonSideMultiplier = (vertexId & 1) ? 1.0 : -1.0;
    
    // 0.0 at the tail of the ribbon, 1.0 at the head of the ribbon
    float progressAlongStreak = float(segmentIndex) / float(kRibbonSamples - 1);
    
    // The actual 0.0-1.0 position on the master guide curve
    float absoluteCurveProgress = mix(streakTailProgress, streakHeadProgress, progressAlongStreak);

    // --- Geometry & Billboarding ---

    float3 centerPosition = fiberPoint(streakInstance, absoluteCurveProgress);
    float3 forwardPosition = fiberPoint(streakInstance, min(absoluteCurveProgress + Ribbon::tangentDt, 1.001));
    
    // Handle Y-axis flipping for water/floor reflections
    centerPosition.y  *= passParams.mirror;
    forwardPosition.y *= passParams.mirror;

    float3 curveTangent = normalize(forwardPosition - centerPosition);
    float3 directionToCamera = normalize(uniforms.cameraPos.xyz - centerPosition);
    
    // Calculate the vector pointing "outward" from the curve to face the camera
    float3 billboardNormalCross = cross(curveTangent, directionToCamera);
    float billboardNormalLength = length(billboardNormalCross);
    
    // Guard against the curve pointing straight at the camera (which breaks the cross product)
    float3 expansionDirection = (billboardNormalLength < 1e-3) ? uniforms.cameraRight.xyz : billboardNormalCross / billboardNormalLength;
    
    // Fade out segments that are pointing straight at the camera to prevent geometric artifacts
    float cameraFacingFade = smoothstep(Ribbon::axisFadeStart, Ribbon::axisFadeEnd, billboardNormalLength);

    // --- Width & Depth of Field ---

    float circleOfConfusion = computeCircleOfConfusion(centerPosition, uniforms, passParams.extraCoc);
    
    // Make the streak thinner at its tail
    float thicknessTaper = mix(Ribbon::tailTaperMin, 1.0, smoothstep(0.0, Ribbon::tailTaperSpan, progressAlongStreak));
    
    // Final half-width of this specific vertex (base width + optical blur expansion)
    float vertexHalfWidth = streakInstance.width * thicknessTaper + circleOfConfusion * Ribbon::cocWidthGain;

    // Extrude the vertex outward from the center line
    float3 offsetWorldPosition = centerPosition + expansionDirection * (ribbonSideMultiplier * vertexHalfWidth);
    vertexOutput.position = uniforms.viewProj * float4(offsetWorldPosition, 1.0);
    vertexOutput.uv = float2(ribbonSideMultiplier, progressAlongStreak);
    vertexOutput.color = streakInstance.color.rgb;

    // --- Alpha & Fading Logic ---

    // Fade out as the ribbon gets heavily defocused
    float defocusFade = 1.0 / (1.0 + circleOfConfusion * Ribbon::focusFadeGain);
    
    // Fade out as the ribbon gets further along the curve (distance fading)
    float depthDimming = mix(Ribbon::depthDimFloor, 1.0, smoothstep(0.0, Ribbon::depthDimSpan, absoluteCurveProgress));
    
    // Global fade for the very beginning and very end of the master curve
    float pathEnvelopeFade = smoothstep(0.0, Ribbon::envelopeFadeIn, absoluteCurveProgress)
                           * (1.0 - smoothstep(Ribbon::envelopeFadeOutStart, 1.0, absoluteCurveProgress));
                           
    // Soften the literal ends of the ribbons so blurred ribbons don't look like cut tape
    float edgeSoftness = saturate(circleOfConfusion * Ribbon::softGain);
    float endFeatherFade = smoothstep(0.0, Ribbon::featherBase + Ribbon::featherSoftGain * edgeSoftness, progressAlongStreak)
                         * (1.0 - smoothstep(Ribbon::featherHeadBase - Ribbon::featherHeadSoftGain * edgeSoftness, 1.0, progressAlongStreak));
                         
    // Composite all alpha modifiers
    vertexOutput.alpha = streakInstance.color.a * passParams.alphaScale * defocusFade * depthDimming * pathEnvelopeFade * endFeatherFade * cameraFacingFade * uniforms.globalAlpha;
    
    // Additional fade out for planar reflections (so the reflection fades as it goes deeper)
    if (passParams.mirror < 0.0) {
        vertexOutput.alpha *= exp(-fabs(centerPosition.y) * Ribbon::reflectionHeightFade);
    }
    
    vertexOutput.soft = edgeSoftness;
    
    return vertexOutput;
}

fragment float4 ribbonFragment(RibbonVarying fragmentInput [[stage_in]])
{
    // uv.x ranges from -1.0 to 1.0 across the width of the ribbon.
    // Squaring it gives a 0.0 to 1.0 curve representing distance from the center line.
    float distanceFromCenterSq = fragmentInput.uv.x * fragmentInput.uv.x;

    // --- Transverse Profile (Width-wise brightness) ---

    // Gaussian falloff for the center line: sharp when in focus, spread out when defocused.
    float coreSharpness = mix(Ribbon::coreSharpFocus, Ribbon::coreSharpSoft, fragmentInput.soft);
    float coreIntensity = exp(-distanceFromCenterSq * coreSharpness);
    
    // Fainter, wider glow surrounding the core
    float haloIntensity = Ribbon::haloGain * exp(-distanceFromCenterSq * Ribbon::haloSharp);
    
    // Combine core and halo. We multiply by an inverted parabola (1.0 - x^2) to ensure
    // the brightness smoothly hits absolute zero at the physical edges of the geometry.
    float edgeFade = saturate(1.0 - distanceFromCenterSq);
    float transverseIntensity = (coreIntensity + haloIntensity) * edgeFade;


    // --- Longitudinal Profile (Length-wise brightness) ---

    // uv.y ranges from 0.0 at the tail of the streak to 1.0 at the head.
    float progressAlongStreak = fragmentInput.uv.y;

    // Brightness ramps up quadratically toward the streak head
    float brightnessRamp = Ribbon::rampFloor + Ribbon::rampGain * (progressAlongStreak * progressAlongStreak);
    
    // The very tip of the head burns brightly.
    // We reduce this "burn" effect if the ribbon is highly out of focus (soft).
    float headBurnMask = smoothstep(Ribbon::hotStart, 1.0, progressAlongStreak);
    float headBurnIntensity = headBurnMask * coreIntensity * (1.0 - fragmentInput.soft * Ribbon::hotSoftLoss);


    // --- Color & Compositing ---

    // Calculate the brightest color for the head of the streak
    float3 hotTintTarget = Ribbon::hotTint * max(fragmentInput.color, Ribbon::hotTintFloor);
    
    // Shift the base color towards the hot tint target based on how close we are to the head
    float3 blendedColor = mix(fragmentInput.color,
                              hotTintTarget,
                              headBurnIntensity * Ribbon::hotMixGain);

    // Composite the cross-section shape, the length-wise ramp, base color, and alpha
    float3 finalRGB = blendedColor * transverseIntensity * brightnessRamp * fragmentInput.alpha * Ribbon::intensity;
    
    // Assuming additive or premultiplied blending setup in the pipeline state,
    // we output 1.0 for the fragment alpha.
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

constant float2 quadCorners[6] = {
    float2(-1.0, -1.0), float2(1.0, -1.0), float2(-1.0, 1.0),
    float2( 1.0, -1.0), float2(1.0,  1.0), float2(-1.0, 1.0),
};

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

    // Generate pseudo-random values for this specific particle based on its unique identity
    float particleSeed = streakInstance.seed * Sparkle::seedStride + float(localParticleIndex) * Sparkle::indexStride;
    float randomPositionOffset = hash1(particleSeed + 1.1);
    float randomScatterX       = hash1(particleSeed + 2.2);
    float randomScatterY       = hash1(particleSeed + 3.3);
    float randomSizeModifier   = hash1(particleSeed + 4.4);
    float randomTwinkleSpeed   = hash1(particleSeed + 5.5);

    // --- Position Along the Streak ---
    
    // Distribute the particle randomly along the visible length of the streak
    float particleCurveProgress = streakInstance.headT - (randomPositionOffset * streakInstance.length);
    float streakTailProgress = max(streakInstance.headT - streakInstance.length, 0.0);
    float streakHeadProgress = min(streakInstance.headT, 1.0);
    
    // If the particle happens to spawn completely off the streak, clip it away
    if (particleCurveProgress < streakTailProgress || particleCurveProgress > streakHeadProgress) {
        vertexOutput.position = float4(0.0, 0.0, 2.0, 1.0);
        vertexOutput.corner = 0.0;
        vertexOutput.color = 0.0;
        vertexOutput.alpha = 0.0;
        vertexOutput.soft = 0.0;
        return vertexOutput;
    }

    // --- Geometry & Billboarding ---

    // Find the exact 3D coordinate on the main streak curve
    float3 centerPosition = fiberPoint(streakInstance, particleCurveProgress);
    
    // Scatter it slightly outward so particles form a cloud around the streak rather than a single line
    centerPosition.x += (randomScatterX - 0.5) * Sparkle::scatterAmp;
    centerPosition.y += (randomScatterY - 0.5) * Sparkle::scatterAmp;
    centerPosition.y *= passParams.mirror; // Handle water/floor reflections

    // Calculate optical blur to expand the particle geometry if it's out of focus
    float circleOfConfusion = computeCircleOfConfusion(centerPosition, uniforms, passParams.extraCoc);
    float particleRadius = mix(Sparkle::sizeMin, Sparkle::sizeMax, randomSizeModifier) + (circleOfConfusion * Sparkle::cocSizeGain);
    
    // Extrude the vertex outward to form a 2D camera-facing quad (billboard)
    float2 cornerMultiplier = quadCorners[vertexId];
    float3 billboardWorldPosition = centerPosition
                                  + (uniforms.cameraRight.xyz * cornerMultiplier.x
                                   + uniforms.cameraUp.xyz * cornerMultiplier.y) * particleRadius;
                                   
    vertexOutput.position = uniforms.viewProj * float4(billboardWorldPosition, 1.0);
    vertexOutput.corner = cornerMultiplier;

    // --- Alpha & Animation ---

    // Calculate the pulsating "twinkle" effect
    float twinkleFrequency = mix(Sparkle::twinkleFreqMin, Sparkle::twinkleFreqMax, randomTwinkleSpeed);
    float twinklePhase = (uniforms.time * twinkleFrequency) + (randomScatterX * Math::tau);
    float twinkleIntensity = Sparkle::twinkleFloor + Sparkle::twinkleAmp * sin(twinklePhase);
    
    // Fade out particles aggressively as they get out of focus (bokeh dims as it expands)
    float defocusDenominator = 1.0 + circleOfConfusion * Sparkle::focusFadeGain;
    float defocusFade = 1.0 / (defocusDenominator * defocusDenominator);
    
    vertexOutput.alpha = passParams.alphaScale * twinkleIntensity * defocusFade * uniforms.globalAlpha;
    
    // Additional dimming for planar reflections
    if (passParams.mirror < 0.0) {
        vertexOutput.alpha *= exp(-fabs(centerPosition.y) * Sparkle::reflectionHeightFade) * Sparkle::reflectionDim;
    }
    
    // Tint the particles toward pure white to make them look hot, carrying over the base fiber color
    vertexOutput.color = mix(streakInstance.color.rgb, Sparkle::whiteTint, Sparkle::whiteMix) * streakInstance.color.a;
    vertexOutput.soft = saturate(circleOfConfusion);
    
    return vertexOutput;
}

fragment float4 particleFragment(ParticleVarying fragmentInput [[stage_in]])
{
    // The 'corner' vector ranges from -1.0 to 1.0 across both axes of the particle quad.
    // The dot product calculates the squared radial distance from the center of the particle.
    float radiusSquared = dot(fragmentInput.corner, fragmentInput.corner);
    float linearRadius = sqrt(radiusSquared);

    // --- Profile 1: In-Focus (Sharp Gaussian Glow) ---
    // A classic steep exponential falloff creating a bright, tight point of light at the center.
    float sharpCoreIntensity = exp(-radiusSquared * Sparkle::coreSharp) * Sparkle::coreGain;

    // --- Profile 2: Out-of-Focus (Flat Bokeh Disk) ---
    // A solid disk that creates a round circle appearance. The edge of the disk
    // transitions from sharp to soft depending on how blurry the particle is.
    float bokehEdgeSoftness = mix(Sparkle::diskEdgeSharp, Sparkle::diskEdgeSoft, fragmentInput.soft);
    float bokehDiskIntensity = smoothstep(1.0, bokehEdgeSoftness, linearRadius) * Sparkle::diskGain;

    // --- Blend & Composition ---
    // Morph between the sharp core and the flat disk based on depth of field blur (softness).
    // We multiply by an inverted parabola (1.0 - radiusSquared) to guarantee the edge drops smoothly to zero.
    float boundaryFade = saturate(1.0 - radiusSquared);
    float combinedShapeIntensity = mix(sharpCoreIntensity, bokehDiskIntensity, fragmentInput.soft) * boundaryFade;

    // Composite color, procedural shape, animated alpha, and global artist intensity settings
    float3 finalRGB = fragmentInput.color * combinedShapeIntensity * fragmentInput.alpha * Sparkle::intensity;

    // Assuming additive or premultiplied blending setup in the pipeline render state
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

vertex FSOut fullscreenVertex(uint vid [[vertex_id]])
{
    float2 pos = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    FSOut out;
    out.position = float4(pos, 0.0, 1.0);
    out.uv = float2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return out;
}

fragment float4 bloomPrefilter(FSOut fragmentInput [[stage_in]],
                               texture2d<float> sourceTexture [[texture(0)]])
{
    constexpr sampler bilinearClampSampler(filter::linear, address::clamp_to_edge);
    
    // Calculate the size of a single pixel (texel) in normalized 0.0-1.0 coordinate space
    float2 texelSize = 1.0 / float2(sourceTexture.get_width(), sourceTexture.get_height());
    
    // Define the four diagonal offset vectors for a 4-tap box filter downsample
    float2 offsetTopLeft     = texelSize * float2(-Bloom::tapOffset, -Bloom::tapOffset);
    float2 offsetTopRight    = texelSize * float2( Bloom::tapOffset, -Bloom::tapOffset);
    float2 offsetBottomLeft  = texelSize * float2(-Bloom::tapOffset,  Bloom::tapOffset);
    float2 offsetBottomRight = texelSize * float2( Bloom::tapOffset,  Bloom::tapOffset);

    // Sample the four neighboring sub-pixels
    float3 accumulatedColor = sourceTexture.sample(bilinearClampSampler, fragmentInput.uv + offsetTopLeft).rgb
                            + sourceTexture.sample(bilinearClampSampler, fragmentInput.uv + offsetTopRight).rgb
                            + sourceTexture.sample(bilinearClampSampler, fragmentInput.uv + offsetBottomLeft).rgb
                            + sourceTexture.sample(bilinearClampSampler, fragmentInput.uv + offsetBottomRight).rgb;
    
    // Scale the accumulated taps down to find the average color profile of the region
    float3 averagedColor = accumulatedColor * Bloom::boxAverage;
    
    // Soft-knee thresholding: Calculate perceived brightness to isolate HDR highlights
    float pixelLuminance = dot(averagedColor, Bloom::lumaWeights);
    float highlightSelectionMask = smoothstep(Bloom::kneeStart, Bloom::kneeEnd, pixelLuminance);
    
    // Discard dark regions and output only the shining highlights intended to feed the bloom pipeline
    return float4(averagedColor * highlightSelectionMask, 1.0);
}

static float3 gaussianBlur(texture2d<float> sourceTexture,
                            sampler textureSampler,
                            float2 centerUV,
                            float2 blurStepDirection)
{
    // Start by sampling the center pixel anchored at the base weight
    float3 accumulatedColor = sourceTexture.sample(textureSampler, centerUV).rgb * Bloom::gauss[0];
    
    // Accumulate the 4 pairs of symmetrical surrounding samples (creating a 9-tap total filter)
    for (int tapIndex = 1; tapIndex < 5; tapIndex++) {
        float2 sampleOffset = blurStepDirection * float(tapIndex);
        
        // Sample symmetrically in both directions along the blur axis
        accumulatedColor += sourceTexture.sample(textureSampler, centerUV + sampleOffset).rgb * Bloom::gauss[tapIndex];
        accumulatedColor += sourceTexture.sample(textureSampler, centerUV - sampleOffset).rgb * Bloom::gauss[tapIndex];
    }
    
    return accumulatedColor;
}

fragment float4 bloomBlurHorizontal(FSOut fragmentInput [[stage_in]],
                                    texture2d<float> sourceTexture [[texture(0)]])
{
    constexpr sampler bilinearClampSampler(filter::linear, address::clamp_to_edge);
    
    // Calculate the horizontal texel offset size based on the texture's total width
    float horizontalStepX = Bloom::blurStepTexels / float(sourceTexture.get_width());
    float2 horizontalBlurStep = float2(horizontalStepX, 0.0);
    
    // Execute the Gaussian blur along the horizontal axis
    float3 blurredColor = gaussianBlur(sourceTexture,
                                       bilinearClampSampler,
                                       fragmentInput.uv,
                                       horizontalBlurStep);
                                       
    return float4(blurredColor, 1.0);
}

fragment float4 bloomBlurVertical(FSOut fragmentInput [[stage_in]],
                                  texture2d<float> sourceTexture [[texture(0)]])
{
    constexpr sampler bilinearClampSampler(filter::linear, address::clamp_to_edge);
    
    // Calculate the vertical texel offset size based on the texture's total height
    float verticalStepY = Bloom::blurStepTexels / float(sourceTexture.get_height());
    float2 verticalBlurStep = float2(0.0, verticalStepY);
    
    // Execute the Gaussian blur along the vertical axis
    float3 blurredColor = gaussianBlur(sourceTexture,
                                       bilinearClampSampler,
                                       fragmentInput.uv,
                                       verticalBlurStep);
                                       
    return float4(blurredColor, 1.0);
}

// Narkowicz ACES filmic curve.
static float3 tonemapACES(float3 hdrColor)
{
    // The ACES approximation is a rational quadratic curve: (a*x^2 + b*x) / (c*x^2 + d*x + e)
    float3 curveNumerator = hdrColor * (Tonemap::a * hdrColor + Tonemap::b);
    float3 curveDenominator = hdrColor * (Tonemap::c * hdrColor + Tonemap::d) + Tonemap::e;
    
    // Evaluate the polynomial curve and clamp the final SDR output color to the valid 0.0 - 1.0 range
    return saturate(curveNumerator / curveDenominator);
}

fragment float4 compositeFragment(FSOut fragmentInput [[stage_in]],
                                  texture2d<float> sceneTexture [[texture(0)]],
                                  texture2d<float> bloomTexture [[texture(1)]],
                                  constant Uniforms& uniforms [[buffer(1)]])
{
    constexpr sampler bilinearClampSampler(filter::linear, address::clamp_to_edge);
    
    // Sample the raw high dynamic range (HDR) color values from both buffers
    float3 baseSceneColor = sceneTexture.sample(bilinearClampSampler, fragmentInput.uv).rgb;
    float3 blurredBloomColor = bloomTexture.sample(bilinearClampSampler, fragmentInput.uv).rgb;
    
    // Combine the base scene with the weighted bloom glow to accumulate the total HDR image
    float3 accumulatedHdrColor = baseSceneColor + (blurredBloomColor * uniforms.bloomIntensity);
    
    // --- Color Grading: Saturation ---
    // Extract perceived brightness to use as a baseline for grayscale interpolation
    float pixelLuminance = dot(accumulatedHdrColor, Bloom::lumaWeights);
    
    // Push the colors outward from the grayscale baseline to boost intensity
    float3 saturatedColor = mix(float3(pixelLuminance), accumulatedHdrColor, uniforms.saturation);
    float3 cleanHdrColor = max(saturatedColor, 0.0); // Guard against negative color values
    
    // --- Final Output Processing ---
    // Scale the color values by the camera exposure setting
    float3 exposedHdrColor = cleanHdrColor * uniforms.exposure;
    
    // Map the unbounded linear HDR values down to standard display space (0.0 to 1.0)
    float3 finalSdrColor = tonemapACES(exposedHdrColor);
    
    return float4(finalSdrColor, 1.0);
}
