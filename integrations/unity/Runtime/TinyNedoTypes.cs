using System;
using UnityEngine;

namespace TinyNedo
{
    /// <summary>How the rest mesh is interpreted when the solver is built. The solver itself, and everything it
    /// outputs, is always WORLD space (gravity, colliders, wind, floor and pin targets are world space).</summary>
    public enum TinyNedoSpace
    {
        /// <summary>Mesh vertices are local to the cloth transform; the transform is baked in at Initialize/Rebuild.</summary>
        Local,
        /// <summary>Mesh vertices are already world space; the transform is ignored.</summary>
        World
    }

    /// <summary>The compute shaders a solver needs. <see cref="Super"/> is only used with v3 weights;
    /// <see cref="Normals"/> is the normals pass.</summary>
    [Serializable]
    public struct TinyNedoShaders
    {
        public ComputeShader Nedo;
        public ComputeShader Physics;
        public ComputeShader Normals;
        public ComputeShader Super;
    }

    /// <summary>Per-step solver parameters. All plain values, read every <see cref="TinyNedoSolver.Step"/>.</summary>
    [Serializable]
    public struct TinyNedoSettings
    {
        [Range(1, 4)] public int substeps;
        [Range(1, 20)] public int iterations;
        public float gravity;
        public float damping;
        public float stretchMu;
        public float areaBulkKa;
        [Range(0.2f, 5f)] public float warpScale;
        [Range(0.2f, 5f)] public float weftScale;
        public Vector3 windVelocity;
        public float windDrag;
        public float windLift;
        public float floorY;

        public static TinyNedoSettings Default => new TinyNedoSettings
        {
            substeps = 2, iterations = 8, gravity = 9.81f, damping = 0.35f, stretchMu = 30f, areaBulkKa = 30f,
            warpScale = 1f, weftScale = 1f, windVelocity = new Vector3(1.5f, 0f, -3.5f), windDrag = 0.24f,
            windLift = 0.12f, floorY = 0f
        };
    }

    /// <summary>A capsule collider in world space: segment A-B, radius, and the velocity the cloth is pushed with.</summary>
    public struct TinyNedoCapsule
    {
        public Vector3 A, B;
        public float Radius;
        public Vector3 Velocity;
    }
}
