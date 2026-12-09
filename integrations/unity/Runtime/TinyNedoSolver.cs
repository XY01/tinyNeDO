using System;
using UnityEngine;

namespace TinyNedo
{
    /// <summary>
    /// The tinyNeDO solver as a plain class: owns the GPU buffers and the compute dispatches, knows nothing about
    /// GameObjects, and takes time as an argument. Build it from <see cref="MeshTopologyData"/> (world space), set
    /// colliders and pin targets, call <see cref="Step"/> from whatever clock you own, and read
    /// <see cref="Positions"/> / <see cref="Normals"/> (world space, float4 per vertex) from a shader.
    /// Buffers are bound once at construction; <see cref="Step"/> allocates no managed memory and uploads only
    /// collider/pin data that changed.
    /// </summary>
    public sealed class TinyNedoSolver : IDisposable
    {
        public const int MaxCapsules = 32;
        public const int V2WeightBytes = 22544;
        public const int V3WeightBytes = 26768;

        static readonly int IdNumVerts = Shader.PropertyToID("_NumVerts"), IdNumFaces = Shader.PropertyToID("_NumFaces"),
            IdNumHinges = Shader.PropertyToID("_NumHinges"), IdNumCapsules = Shader.PropertyToID("_NumCapsules"),
            IdUsePins = Shader.PropertyToID("_UsePinTargets"), IdDt = Shader.PropertyToID("_Dt"),
            IdGravity = Shader.PropertyToID("_Gravity"), IdDamping = Shader.PropertyToID("_Damping"),
            IdMu = Shader.PropertyToID("_Mu"), IdBulk = Shader.PropertyToID("_Bulk"),
            IdSlope = Shader.PropertyToID("_StretchSlope"), IdFloorY = Shader.PropertyToID("_FloorY"),
            IdWind = Shader.PropertyToID("_WindVec"), IdAniso = Shader.PropertyToID("_AnisoParams"),
            IdNumReduce = Shader.PropertyToID("_NumReduceParts"), IdNumClusters = Shader.PropertyToID("_NumClusters"),
            IdSuperClusters = Shader.PropertyToID("num_clusters"), IdSuperCount = Shader.PropertyToID("num_supers");

        readonly ComputeShader _nedo, _physics, _normals, _super; // private instances: bindings are per solver
        readonly GraphicsBuffer[] _owned;
        readonly GraphicsBuffer _posBuf, _normalsBuf, _capsulesBuf, _pinTargetsBuf;
        readonly int _numVerts, _numFaces, _numHinges, _numClusters, _numSupers, _reduceParts;
        readonly int _wgV, _wgC, _wgEl, _wgS, _wgSVec, _wgF;
        readonly int _kPrepare, _kVertGrad, _kElastic, _kDatApplyPred, _kDatApply, _kFinish;
        readonly int _kReduce, _kEncode, _kRestrict, _kCoarse1, _kCoarse2, _kProlong, _kUpdate, _kNedoFinish;
        readonly int _kSuperClear, _kSuperRestrict, _kSuperHop1, _kSuperHop2, _kSuperProlong;
        readonly int _kNormClear, _kNormAccum, _kNormNormalize;
        readonly Vector4[] _capsuleUpload = new Vector4[MaxCapsules * 3];
        int _numCapsules;
        bool _usePins;

        public int NumVerts => _numVerts;
        public int NumSupers => _numSupers;
        /// <summary>True when the v3 super-cluster level runs (v3 weights, super shader, a mesh big enough to have one).</summary>
        public bool UsesSuperLevel { get; }
        /// <summary>World-space positions, float4 per vertex (w = mass). Bind as <c>_TinyNedoPositions</c>.</summary>
        public GraphicsBuffer Positions => _posBuf;
        /// <summary>World-space unit vertex normals, float4 per vertex. Bind as <c>_TinyNedoNormals</c>.</summary>
        public GraphicsBuffer Normals => _normalsBuf;

        /// <param name="weights">tiny_nedo_v2_w32.f16.bin (22,544 bytes) or tiny_nedo_v3_w32.f16.bin (26,768 bytes).</param>
        /// <param name="topo">From <see cref="TinyNedoMeshBuilder"/>; positions must be world space.</param>
        /// <param name="useSuperLevel">Run the v3 level when the weights and shader allow it; false runs v3 weights as v2.</param>
        public TinyNedoSolver(in TinyNedoShaders shaders, byte[] weights, in MeshTopologyData topo, bool useSuperLevel = true)
        {
            if (shaders.Nedo == null || shaders.Physics == null || shaders.Normals == null)
                throw new ArgumentException("Nedo, Physics and Normals compute shaders are required.");
            if (weights == null || (weights.Length != V2WeightBytes && weights.Length != V3WeightBytes))
                throw new ArgumentException($"Weights must be {V2WeightBytes} (v2) or {V3WeightBytes} (v3) bytes, got {weights?.Length ?? 0}.");

            _numVerts = topo.Positions.Length;
            _numFaces = topo.FaceArea.Length;
            _numHinges = topo.HingeWeights.Length;
            _numClusters = topo.ClusterInvSize.Length;
            _numSupers = topo.NumSupers;
            _reduceParts = (_numVerts + 63) / 64;
            UsesSuperLevel = useSuperLevel && weights.Length == V3WeightBytes && shaders.Super != null && _numSupers > 0;

            _nedo = UnityEngine.Object.Instantiate(shaders.Nedo);
            _physics = UnityEngine.Object.Instantiate(shaders.Physics);
            _normals = UnityEngine.Object.Instantiate(shaders.Normals);
            if (UsesSuperLevel) _super = UnityEngine.Object.Instantiate(shaders.Super);

            var packedW = new uint[weights.Length / 4];
            Buffer.BlockCopy(weights, 0, packedW, 0, weights.Length);

            var velInit = new Vector4[_numVerts];
            for (int i = 0; i < _numVerts; i++) velInit[i] = new Vector4(0, 0, 0, topo.Pinned[i]);
            float initLs = Mathf.Log(1e-4f);

            var weightsBuf = MakeBuf(packedW, 4);
            _posBuf = MakeBuf(topo.Positions, 16);
            var velBuf = MakeBuf(velInit, 16);
            var inertialBuf = MakeBuf(topo.Positions, 16);
            var candidateBuf = MakeBuf(topo.Positions, 16);
            var predDispBuf = MakeEmpty(_numVerts, 16);
            var gradBuf = MakeEmpty(_numVerts * 4, 4);
            var rawGradBuf = MakeEmpty(_numVerts, 16);
            var lastGradBuf = MakeEmpty(_numVerts, 16);
            var lastUpdateBuf = MakeEmpty(_numVerts, 16);
            var logScaleBuf = MakeBuf(new[] { new Vector4(initLs, initLs, initLs, 0), new Vector4(initLs, initLs, initLs, 0) }, 16);
            var updateOutBuf = MakeEmpty(_numVerts, 16);
            var reduceStatsBuf = MakeEmpty(_reduceParts, 16);
            var h0Buf = MakeEmpty(_numVerts * 32, 4);
            var vBuf = MakeEmpty(_numVerts * 32, 4);
            var dirBuf = MakeEmpty(_numVerts, 16);
            var poolAccBuf = MakeEmpty(32, 4);
            var coarseAccBuf = MakeEmpty(_numClusters * 32, 4);
            var coarseHBuf = MakeEmpty(_numClusters * 32, 4);
            var coarseOutBuf = MakeEmpty(_numClusters * 32, 4);
            var facesBuf = MakeBuf(topo.Faces, 16);
            var dmBuf = MakeBuf(topo.FaceDmInv, 16);
            var areaBuf = MakeBuf(topo.FaceArea, 4);
            var hingesBuf = MakeBuf(topo.Hinges.Length > 0 ? topo.Hinges : new uint[4], 16);
            var hingeWBuf = MakeBuf(topo.HingeWeights.Length > 0 ? topo.HingeWeights : new float[1], 4);
            var csrRowBuf = MakeBuf(topo.CsrRowPtr, 4);
            var csrNbrBuf = MakeBuf(topo.CsrNeighbors, 4);
            var clusterIdBuf = MakeBuf(topo.ClusterId, 4);
            var clusterInvBuf = MakeBuf(topo.ClusterInvSize, 4);
            var coarseRowBuf = MakeBuf(topo.CoarseRowPtr, 4);
            var coarseNbrBuf = MakeBuf(topo.CoarseNeighbors, 4);
            _capsulesBuf = MakeEmpty(MaxCapsules * 3, 16);
            _pinTargetsBuf = MakeEmpty(_numVerts, 16);
            _normalsBuf = MakeEmpty(_numVerts, 16);
            var normAccBuf = MakeEmpty(_numVerts * 4, 4);

            var owned = new System.Collections.Generic.List<GraphicsBuffer>
            {
                weightsBuf, _posBuf, velBuf, inertialBuf, candidateBuf, predDispBuf, gradBuf, rawGradBuf, lastGradBuf,
                lastUpdateBuf, logScaleBuf, updateOutBuf, reduceStatsBuf, h0Buf, vBuf, dirBuf, poolAccBuf, coarseAccBuf,
                coarseHBuf, coarseOutBuf, facesBuf, dmBuf, areaBuf, hingesBuf, hingeWBuf, csrRowBuf, csrNbrBuf,
                clusterIdBuf, clusterInvBuf, coarseRowBuf, coarseNbrBuf, _capsulesBuf, _pinTargetsBuf, _normalsBuf, normAccBuf
            };

            _kPrepare = _physics.FindKernel("PrepareStep");
            _kVertGrad = _physics.FindKernel("VertexGradSDF");
            _kElastic = _physics.FindKernel("ClothElasticGrad");
            _kDatApplyPred = _physics.FindKernel("DatApplyPred");
            _kDatApply = _physics.FindKernel("DatApplyAndAccept");
            _kFinish = _physics.FindKernel("FinishStep");
            _kReduce = _nedo.FindKernel("NedoReduce");
            _kEncode = _nedo.FindKernel("NedoEncode");
            _kRestrict = _nedo.FindKernel("NedoRestrict");
            _kCoarse1 = _nedo.FindKernel("NedoCoarse1");
            _kCoarse2 = _nedo.FindKernel("NedoCoarse2");
            _kProlong = _nedo.FindKernel("NedoProlong");
            _kUpdate = _nedo.FindKernel("NedoUpdate");
            _kNedoFinish = _nedo.FindKernel("NedoFinish");
            _kNormClear = _normals.FindKernel("NormalsClear");
            _kNormAccum = _normals.FindKernel("NormalsAccumulate");
            _kNormNormalize = _normals.FindKernel("NormalsNormalize");

            // Bind everything once. The compute shader instances are private to this solver, so bindings persist.
            int[] pk = { _kPrepare, _kVertGrad, _kElastic, _kDatApplyPred, _kDatApply, _kFinish };
            foreach (int k in pk)
            {
                _physics.SetBuffer(k, "_PosCurr", _posBuf);
                _physics.SetBuffer(k, "_VelCurr", velBuf);
                _physics.SetBuffer(k, "_Inertial", inertialBuf);
                _physics.SetBuffer(k, "_Candidate", candidateBuf);
                _physics.SetBuffer(k, "_PredDisp", predDispBuf);
                _physics.SetBuffer(k, "_GradU32", gradBuf);
                _physics.SetBuffer(k, "_RawGrad", rawGradBuf);
                _physics.SetBuffer(k, "_LastGrad", lastGradBuf);
                _physics.SetBuffer(k, "_LastUpdate", lastUpdateBuf);
                _physics.SetBuffer(k, "_UpdateOut", updateOutBuf);
                _physics.SetBuffer(k, "_LogScale", logScaleBuf);
                _physics.SetBuffer(k, "_Capsules", _capsulesBuf);
                _physics.SetBuffer(k, "_PinTargets", _pinTargetsBuf);
            }
            _physics.SetBuffer(_kElastic, "_Faces", facesBuf);
            _physics.SetBuffer(_kElastic, "_FaceDmInv", dmBuf);
            _physics.SetBuffer(_kElastic, "_FaceArea", areaBuf);
            _physics.SetBuffer(_kElastic, "_Hinges", hingesBuf);
            _physics.SetBuffer(_kElastic, "_HingeWeight", hingeWBuf);

            int[] nk = { _kReduce, _kEncode, _kRestrict, _kCoarse1, _kCoarse2, _kProlong, _kUpdate, _kNedoFinish };
            foreach (int k in nk)
            {
                _nedo.SetBuffer(k, "_WeightsPacked", weightsBuf);
                _nedo.SetBuffer(k, "_GradIn", gradBuf);
                _nedo.SetBuffer(k, "_RawGrad", rawGradBuf);
                _nedo.SetBuffer(k, "_LastGrad", lastGradBuf);
                _nedo.SetBuffer(k, "_LastUpdate", lastUpdateBuf);
                _nedo.SetBuffer(k, "_LogScale", logScaleBuf);
                _nedo.SetBuffer(k, "_UpdateOut", updateOutBuf);
                _nedo.SetBuffer(k, "_ReduceStats", reduceStatsBuf);
                _nedo.SetBuffer(k, "_H0Buf", h0Buf);
                _nedo.SetBuffer(k, "_VBuf", vBuf);
                _nedo.SetBuffer(k, "_DirBuf", dirBuf);
                _nedo.SetBuffer(k, "_PoolAcc", poolAccBuf);
                _nedo.SetBuffer(k, "_CoarseAcc", coarseAccBuf);
                _nedo.SetBuffer(k, "_CoarseH", coarseHBuf);
                _nedo.SetBuffer(k, "_CoarseOut", coarseOutBuf);
                _nedo.SetBuffer(k, "_CsrRowPtr", csrRowBuf);
                _nedo.SetBuffer(k, "_CsrNeighbors", csrNbrBuf);
                _nedo.SetBuffer(k, "_ClusterId", clusterIdBuf);
                _nedo.SetBuffer(k, "_ClusterInvSize", clusterInvBuf);
                _nedo.SetBuffer(k, "_CoarseRowPtr", coarseRowBuf);
                _nedo.SetBuffer(k, "_CoarseNeighbors", coarseNbrBuf);
            }

            foreach (int k in new[] { _kNormClear, _kNormAccum, _kNormNormalize })
            {
                _normals.SetBuffer(k, "_PosCurr", _posBuf);
                _normals.SetBuffer(k, "_Faces", facesBuf);
                _normals.SetBuffer(k, "_NormAcc", normAccBuf);
                _normals.SetBuffer(k, "_Normals", _normalsBuf);
            }
            _normals.SetInt(IdNumVerts, _numVerts);
            _normals.SetInt(IdNumFaces, _numFaces);

            _nedo.SetInt(IdNumVerts, _numVerts);
            _nedo.SetInt(IdNumReduce, _reduceParts);
            _nedo.SetInt(IdNumClusters, _numClusters);

            if (UsesSuperLevel)
            {
                var superIdBuf = MakeBuf(topo.SuperId, 4);
                var superInvBuf = MakeBuf(topo.SuperInvSize, 4);
                var superRowBuf = MakeBuf(topo.SuperRowPtr, 4);
                var superNbrBuf = MakeBuf(topo.SuperNeighbors, 4);
                var superAccBuf = MakeEmpty(_numSupers * 32, 4);
                var superHBuf = MakeEmpty(_numSupers * 32, 4);
                var superOutBuf = MakeEmpty(_numSupers * 32, 4);
                owned.AddRange(new[] { superIdBuf, superInvBuf, superRowBuf, superNbrBuf, superAccBuf, superHBuf, superOutBuf });
                _kSuperClear = _super.FindKernel("SuperClear");
                _kSuperRestrict = _super.FindKernel("SuperRestrict");
                _kSuperHop1 = _super.FindKernel("SuperHop1");
                _kSuperHop2 = _super.FindKernel("SuperHop2");
                _kSuperProlong = _super.FindKernel("SuperProlong");
                foreach (int k in new[] { _kSuperClear, _kSuperRestrict, _kSuperHop1, _kSuperHop2, _kSuperProlong })
                {
                    _super.SetBuffer(k, "weights_u32", weightsBuf);
                    _super.SetBuffer(k, "super_id", superIdBuf);
                    _super.SetBuffer(k, "super_inv_size", superInvBuf);
                    _super.SetBuffer(k, "super_row_ptr", superRowBuf);
                    _super.SetBuffer(k, "super_neighbors", superNbrBuf);
                    _super.SetBuffer(k, "coarse_h", coarseHBuf);
                    _super.SetBuffer(k, "super_acc", superAccBuf);
                    _super.SetBuffer(k, "super_h", superHBuf);
                    _super.SetBuffer(k, "super_out", superOutBuf);
                }
                _super.SetInt(IdSuperClusters, _numClusters);
                _super.SetInt(IdSuperCount, _numSupers);
            }

            _owned = owned.ToArray();
            _wgV = (_numVerts + 63) / 64;
            _wgC = (_numClusters + 63) / 64;
            _wgEl = (Mathf.Max(_numFaces, _numHinges) + 63) / 64;
            _wgS = (_numSupers + 63) / 64;
            _wgSVec = (_numSupers * 32 + 63) / 64;
            _wgF = (_numFaces + 63) / 64;
            ComputeNormals();
        }

        /// <summary>Upload world-space capsules (first <paramref name="count"/> of <paramref name="capsules"/>, max 32).
        /// Skips the GPU upload when nothing changed.</summary>
        public void SetCapsules(TinyNedoCapsule[] capsules, int count)
        {
            count = Mathf.Clamp(count, 0, MaxCapsules);
            bool changed = count != _numCapsules;
            for (int c = 0; c < count; c++)
            {
                var k = capsules[c];
                var v0 = new Vector4(k.A.x, k.A.y, k.A.z, k.Radius);
                var v1 = new Vector4(k.B.x, k.B.y, k.B.z, 0f);
                var v2 = new Vector4(k.Velocity.x, k.Velocity.y, k.Velocity.z, 0f);
                if (!changed && (_capsuleUpload[c * 3] != v0 || _capsuleUpload[c * 3 + 1] != v1 || _capsuleUpload[c * 3 + 2] != v2)) changed = true;
                _capsuleUpload[c * 3] = v0; _capsuleUpload[c * 3 + 1] = v1; _capsuleUpload[c * 3 + 2] = v2;
            }
            _numCapsules = count;
            if (changed && count > 0) _capsulesBuf.SetData(_capsuleUpload, 0, 0, count * 3);
        }

        /// <summary>Upload moving pin targets: one float4 per vertex, xyz world position, w = 1 for a pinned vertex.
        /// Call only when targets changed. <paramref name="enabled"/> false returns to the pins' rest positions.</summary>
        public void SetPinTargets(Vector4[] worldTargets, bool enabled)
        {
            _usePins = enabled;
            if (enabled) _pinTargetsBuf.SetData(worldTargets);
        }

        /// <summary>One solver step of <paramref name="dt"/> seconds (split into settings.substeps). No allocation.</summary>
        public void Step(float dt, in TinyNedoSettings s)
        {
            int substeps = Mathf.Max(s.substeps, 1);
            float bulk = s.stretchMu + s.areaBulkKa;
            float slope = (bulk * (1e-10f - 1f) - s.stretchMu) / 2e-10f;
            _physics.SetInt(IdNumVerts, _numVerts);
            _physics.SetInt(IdNumFaces, _numFaces);
            _physics.SetInt(IdNumHinges, _numHinges);
            _physics.SetInt(IdNumCapsules, _numCapsules);
            _physics.SetInt(IdUsePins, _usePins ? 1 : 0);
            _physics.SetFloat(IdDt, dt / substeps);
            _physics.SetFloat(IdGravity, s.gravity);
            _physics.SetFloat(IdDamping, s.damping);
            _physics.SetFloat(IdMu, s.stretchMu);
            _physics.SetFloat(IdBulk, bulk);
            _physics.SetFloat(IdSlope, slope);
            _physics.SetFloat(IdFloorY, s.floorY);
            _physics.SetVector(IdWind, new Vector4(s.windVelocity.x, s.windVelocity.y, s.windVelocity.z, s.windDrag));
            _physics.SetVector(IdAniso, new Vector4(s.warpScale, s.weftScale, s.windLift, s.floorY));

            for (int sub = 0; sub < substeps; sub++)
            {
                _physics.Dispatch(_kPrepare, _wgV, 1, 1);
                _physics.Dispatch(_kDatApplyPred, _wgV, 1, 1);
                for (int it = 0; it < s.iterations; it++)
                {
                    _physics.Dispatch(_kVertGrad, _wgV, 1, 1);
                    _physics.Dispatch(_kElastic, _wgEl, 1, 1);

                    _nedo.Dispatch(_kReduce, _wgV, 1, 1);
                    _nedo.Dispatch(_kEncode, _wgV, 1, 1);
                    _nedo.Dispatch(_kRestrict, _wgV, 1, 1);
                    _nedo.Dispatch(_kCoarse1, _wgC, 1, 1);
                    if (UsesSuperLevel)
                    {
                        _super.Dispatch(_kSuperClear, _wgSVec, 1, 1);
                        _super.Dispatch(_kSuperRestrict, _wgC, 1, 1);
                        _super.Dispatch(_kSuperHop1, _wgS, 1, 1);
                        _super.Dispatch(_kSuperHop2, _wgS, 1, 1);
                        _super.Dispatch(_kSuperProlong, _wgC, 1, 1);
                    }
                    _nedo.Dispatch(_kCoarse2, _wgC, 1, 1);
                    _nedo.Dispatch(_kProlong, _wgV, 1, 1);
                    _nedo.Dispatch(_kUpdate, _wgV, 1, 1);
                    _nedo.Dispatch(_kNedoFinish, _wgV, 1, 1);

                    _physics.Dispatch(_kDatApply, _wgV, 1, 1);
                }
                _physics.Dispatch(_kFinish, _wgV, 1, 1);
            }
            ComputeNormals();
        }

        void ComputeNormals()
        {
            _normals.Dispatch(_kNormClear, _wgV, 1, 1);
            _normals.Dispatch(_kNormAccum, _wgF, 1, 1);
            _normals.Dispatch(_kNormNormalize, _wgV, 1, 1);
        }

        /// <summary>Blocking GPU readback of the positions, for tests and tools only (a frame-loop stall).</summary>
        public void ReadbackPositions(Vector4[] dst) => _posBuf.GetData(dst, 0, 0, _numVerts);

        public void Dispose()
        {
            if (_owned == null) return;
            foreach (var b in _owned) b?.Release();
            if (_nedo != null) UnityEngine.Object.Destroy(_nedo);
            if (_physics != null) UnityEngine.Object.Destroy(_physics);
            if (_normals != null) UnityEngine.Object.Destroy(_normals);
            if (_super != null) UnityEngine.Object.Destroy(_super);
        }

        static GraphicsBuffer MakeBuf<T>(T[] data, int stride) where T : struct
        {
            var b = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(data.Length, 1), stride);
            if (data.Length > 0) b.SetData(data);
            return b;
        }

        static GraphicsBuffer MakeEmpty(int count, int stride) =>
            new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(count, 1), stride);
    }
}
