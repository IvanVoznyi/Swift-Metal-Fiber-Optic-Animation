//
//  ShaderTypes.h
//  Single source of truth for types and layout constants shared between
//  Swift and Metal. Included by Shaders.metal directly and imported into
//  Swift via BridgingHeader.h — change anything here and BOTH sides see it.
//

#ifndef ShaderTypes_h
#define ShaderTypes_h

#ifdef __METAL_VERSION__
    #define SHADER_CONST constant          // Metal: program-scope constant address space
#else
    #import <Foundation/Foundation.h>
    #define SHADER_CONST static const      // C/Swift: imported as a typed constant
#endif

#include <simd/simd.h>

// MARK: - Shared layout constants (drawn instanced geometry)

SHADER_CONST unsigned int kRibbonSamples      = 96;  // vertices per ribbon = 2×
SHADER_CONST unsigned int kParticlesPerStreak = 6;
SHADER_CONST unsigned int kGuideCount         = 7;   // rows in GUIDE_POINTS
SHADER_CONST unsigned int kGuidePointCount    = 6;   // control points per guide

// MARK: - Shared types

typedef struct
{
    matrix_float4x4 viewProj;
    vector_float4   cameraPos;
    vector_float4   cameraRight;
    vector_float4   cameraUp;
    float           time;
    float           focusDist;
    float           cocScale;
    float           globalAlpha;
    float           bloomIntensity;  // bloom energy added in the composite pass
    float           exposure;        // pre-tonemap exposure
    float           saturation;      // >1 boosts color richness in the composite
    float           pad;
} Uniforms;

typedef struct
{
    float mirror;      // +1 main scene, -1 floor reflection
    float alphaScale;
    float extraCoc;
    float pad;
} PassParams;

/// One visible light streak riding a fiber guide curve.
typedef struct
{
    vector_float4 color;      // rgb tint, a = brightness multiplier
    float         laneX;      // lateral offset within the bundle
    float         guideIndex; // which GUIDE_POINTS row the fiber follows
    float         bowY;       // per-fiber vertical bow amplitude
    float         baseY;      // per-fiber height offset
    float         headT;      // streak head position along the path [0…1+]
    float         length;     // streak length in path units
    float         width;      // ribbon core width (world units)
    float         seed;       // per-streak: particles, twinkle
    float         fiberSeed;  // per-fiber: stable path variation
    float         pad0;
    float         pad1;
    float         pad2;
} StreakInstance;

#endif /* ShaderTypes_h */
