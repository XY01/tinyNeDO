using System;
using UnityEngine;

namespace TinyNedo
{
    /// <summary>
    /// Thin MonoBehaviour over <see cref="TinyNedoSolver"/>. It gathers collider and pin data from the scene, hands
    /// them to the solver, and binds the solver's GPU buffers to the renderer as <c>_TinyNedoPositions</c> and
    /// <c>_TinyNedoNormals</c> (both WORLD space, see TinyNedo.hlsl). It has no Update: call <see cref="Step"/> from
    /// your own clock, or tick <see cref="stepInFixedUpdate"/> for the simple case.
    /// Setup is explicit: <see cref="Initialize"/> / <see cref="Rebuild"/> (also run from Start unless you untick
    /// <see cref="initializeOnStart"/>). Rebuild after changing the mesh, transform, pins, collider list or weights.
    /// </summary>
    [RequireComponent(typeof(MeshFilter), typeof(MeshRenderer))]
    public class TinyNedoCloth : MonoBehaviour
    {
        [Header("Assets")]
        public TextAsset weightsF16Bin;        // tiny_nedo_v2_w32.f16.bin (22,544 B) or tiny_nedo_v3_w32.f16.bin (26,768 B)
        public ComputeShader nedoShader;       // TinyNedoV2.compute
        public ComputeShader physicsShader;    // TinyNedoPhysics.compute
        public ComputeShader normalsShader;    // TinyNedoNormals.compute
        public ComputeShader superShader;      // TinyNedoV3Super.compute (only used with v3 weights)
        [Tooltip("Run the v3 super-cluster level when v3 weights and the super shader are assigned.")]
        public bool useSuperLevel = true;

        [Header("Setup")]
        public bool initializeOnStart = true;
        [Tooltip("Local: mesh vertices are local to this transform (baked at Initialize). World: already world space.")]
        public TinyNedoSpace meshSpace = TinyNedoSpace.Local;
        [Tooltip("Render bounds are the rest-pose world AABB grown by this fraction of its largest side, because the solver moves vertices on the GPU.")]
        [Min(0f)] public float boundsPadding = 1f;

        [Header("Time")]
        [Tooltip("Call Step(dt) from Time.fixedDeltaTime. Leave off to drive Step(dt) from your own clock.")]
        public bool stepInFixedUpdate;

        [Header("Solver")]
        public TinyNedoSettings settings = TinyNedoSettings.Default;

        [Header("Colliders and pins")]
        public CapsuleCollider[] capsuleColliders = Array.Empty<CapsuleCollider>();
        public Transform pinParentBone;

        TinyNedoSolver _solver;
        MeshRenderer _renderer;
        MaterialPropertyBlock _mpb;
        TinyNedoCapsule[] _capsules;
        Vector3[] _prevMid;
        int[] _pinIdx;
        Vector3[] _pinLocal;
        Vector4[] _pinTargets;
        bool _pinsEnabled;

        static readonly int IdPositions = Shader.PropertyToID("_TinyNedoPositions");
        static readonly int IdNormals = Shader.PropertyToID("_TinyNedoNormals");

        public bool IsInitialized => _solver != null;
        public TinyNedoSolver Solver => _solver;
        public GraphicsBuffer Positions => _solver?.Positions;
        public GraphicsBuffer Normals => _solver?.Normals;

        void Start()
        {
            if (initializeOnStart && _solver == null) Initialize();
        }

        void FixedUpdate()
        {
            if (stepInFixedUpdate && _solver != null) Step(Time.fixedDeltaTime);
        }

        void OnDestroy() => Dispose();

        /// <summary>Build the solver from the current mesh, transform, pins, colliders and weights.</summary>
        public void Initialize()
        {
            Dispose();
            _renderer = GetComponent<MeshRenderer>();
            var mesh = GetComponent<MeshFilter>().sharedMesh;
            var topo = TinyNedoMeshBuilder.BuildFromUnityMesh(mesh, meshSpace == TinyNedoSpace.Local ? transform : null);
            var shaders = new TinyNedoShaders { Nedo = nedoShader, Physics = physicsShader, Normals = normalsShader, Super = superShader };
            _solver = new TinyNedoSolver(shaders, weightsF16Bin.bytes, topo, useSuperLevel);
            int n = topo.Positions.Length;

            // Pins that follow a bone: remember each pinned vertex in the bone's local space.
            _pinsEnabled = false;
            if (pinParentBone != null)
            {
                int count = 0;
                for (int i = 0; i < n; i++) if (topo.Pinned[i] > 0.5f) count++;
                _pinIdx = new int[count]; _pinLocal = new Vector3[count]; _pinTargets = new Vector4[n];
                int k = 0;
                for (int i = 0; i < n; i++)
                    if (topo.Pinned[i] > 0.5f)
                    {
                        _pinIdx[k] = i;
                        _pinLocal[k++] = pinParentBone.InverseTransformPoint(topo.Positions[i]);
                    }
                _pinsEnabled = count > 0;
            }

            int nc = Mathf.Min(capsuleColliders.Length, TinyNedoSolver.MaxCapsules);
            _capsules = new TinyNedoCapsule[nc];
            _prevMid = new Vector3[nc];
            for (int c = 0; c < nc; c++) if (capsuleColliders[c] != null) _prevMid[c] = CapsuleCenter(capsuleColliders[c]);

            SetBounds(topo);
            _mpb ??= new MaterialPropertyBlock();
            _mpb.SetBuffer(IdPositions, _solver.Positions);
            _mpb.SetBuffer(IdNormals, _solver.Normals);
            _renderer.SetPropertyBlock(_mpb);
        }

        /// <summary>Tear down and build again (new topology, pins, colliders, weights or transform).</summary>
        public void Rebuild() => Initialize();

        /// <summary>Advance the cloth by <paramref name="dt"/> seconds. Allocation-free; call from your own clock.</summary>
        public void Step(float dt)
        {
            if (_solver == null || dt <= 0f) return;
            float invDt = 1f / Mathf.Max(dt, 1e-4f);
            int n = 0;
            for (int c = 0; c < _capsules.Length; c++)
            {
                var col = capsuleColliders[c];
                if (col == null) continue;
                Vector3 center = CapsuleCenter(col);
                Transform t = col.transform;
                Vector3 axis = col.direction == 0 ? t.right : (col.direction == 1 ? t.up : t.forward);
                Vector3 ls = t.lossyScale;
                float scaleR = col.direction == 0 ? Mathf.Max(Mathf.Abs(ls.y), Mathf.Abs(ls.z))
                             : col.direction == 1 ? Mathf.Max(Mathf.Abs(ls.x), Mathf.Abs(ls.z)) : Mathf.Max(Mathf.Abs(ls.x), Mathf.Abs(ls.y));
                float scaleH = col.direction == 0 ? Mathf.Abs(ls.x) : (col.direction == 1 ? Mathf.Abs(ls.y) : Mathf.Abs(ls.z));
                float radius = col.radius * scaleR;
                float halfLen = Mathf.Max(col.height * scaleH * 0.5f - radius, 0f);
                _capsules[n] = new TinyNedoCapsule
                {
                    A = center - axis * halfLen, B = center + axis * halfLen, Radius = radius,
                    Velocity = (center - _prevMid[c]) * invDt
                };
                _prevMid[c] = center;
                n++;
            }
            _solver.SetCapsules(_capsules, n);

            if (_pinsEnabled)
            {
                bool dirty = false;
                for (int k = 0; k < _pinIdx.Length; k++)
                {
                    Vector3 wp = pinParentBone.TransformPoint(_pinLocal[k]);
                    var v = new Vector4(wp.x, wp.y, wp.z, 1f);
                    if (_pinTargets[_pinIdx[k]] != v) { _pinTargets[_pinIdx[k]] = v; dirty = true; }
                }
                if (dirty) _solver.SetPinTargets(_pinTargets, true);
            }
            _solver.Step(dt, settings);
        }

        /// <summary>Release the GPU buffers. Safe to call twice; <see cref="Initialize"/> builds again.</summary>
        public void Dispose()
        {
            _solver?.Dispose();
            _solver = null;
            if (_renderer != null) _renderer.SetPropertyBlock(null);
        }

        static Vector3 CapsuleCenter(CapsuleCollider c) => c.transform.TransformPoint(c.center);

        // The shader writes world-space vertices, so the mesh bounds the renderer culls with must cover where the
        // cloth can go. Grow the rest-pose world AABB, then express it in this transform's local space.
        void SetBounds(in MeshTopologyData topo)
        {
            Vector3 mn = Vector3.one * float.MaxValue, mx = -mn;
            for (int i = 0; i < topo.Positions.Length; i++)
            {
                Vector3 p = topo.Positions[i];
                mn = Vector3.Min(mn, p); mx = Vector3.Max(mx, p);
            }
            Vector3 size = mx - mn;
            Vector3 pad = Vector3.one * (Mathf.Max(size.x, Mathf.Max(size.y, size.z)) * boundsPadding);
            mn -= pad; mx += pad;
            var local = new Bounds(transform.InverseTransformPoint((mn + mx) * 0.5f), Vector3.zero);
            for (int c = 0; c < 8; c++)
                local.Encapsulate(transform.InverseTransformPoint(new Vector3((c & 1) == 0 ? mn.x : mx.x, (c & 2) == 0 ? mn.y : mx.y, (c & 4) == 0 ? mn.z : mx.z)));
            _renderer.localBounds = local;
        }
    }
}
