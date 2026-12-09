using System;
using System.Collections.Generic;
using UnityEngine;

namespace TinyNedo
{
    public struct MeshTopologyData
    {
        public Vector4[] Positions;       // (x, y, z, mass)
        public float[] Pinned;            // [N]
        public uint[] Faces;              // [F * 4]
        public Vector4[] FaceDmInv;       // [F]
        public float[] FaceArea;          // [F]
        public uint[] Hinges;             // [H * 4]
        public float[] HingeWeights;      // [H]
        public uint[] CsrRowPtr;          // [N + 1]
        public uint[] CsrNeighbors;       // [nnz]
        public uint[] ClusterId;          // [N]
        public float[] ClusterInvSize;    // [C]
        public uint[] CoarseRowPtr;       // [C + 1]
        public uint[] CoarseNeighbors;    // [c_nnz]
        // v3 super level: clusters of clusters
        public uint[] SuperId;            // [C]
        public float[] SuperInvSize;      // [S]
        public uint[] SuperRowPtr;        // [S + 1]
        public uint[] SuperNeighbors;     // [s_nnz]
        public int NumSupers => SuperInvSize != null ? SuperInvSize.Length : 0;
    }

    /// <summary>
    /// Converts any Unity Mesh into tinyNeDO v2 multigrid cloth buffers (CSR 1-ring +
    /// 2-level V-cycle ~16-vertex coarse clusters + local tangent Dm^-1 + dihedral hinges).
    /// Pin vertices by painting Vertex Color Red > 0.5 or passing a predicate.
    /// </summary>
    public static class TinyNedoMeshBuilder
    {
        public static MeshTopologyData BuildFromUnityMesh(
            Mesh mesh,
            Transform localToWorld = null,
            float density = 0.25f,
            float bendingStiffness = 1.2e-4f,
            Func<Vector3, int, bool> pinPredicate = null,
            int targetClusterSize = 16
        )
        {
            var verts = mesh.vertices;
            var tris = mesh.triangles;
            var colors = mesh.colors;
            int N = verts.Length;
            int F = tris.Length / 3;

            var worldVerts = new Vector3[N];
            for (int i = 0; i < N; i++)
                worldVerts[i] = localToWorld != null ? localToWorld.TransformPoint(verts[i]) : verts[i];

            var positions = new Vector4[N];
            var pinned = new float[N];
            var massAcc = new float[N];

            for (int i = 0; i < N; i++)
            {
                bool isPin = pinPredicate != null
                    ? pinPredicate(worldVerts[i], i)
                    : (colors != null && colors.Length == N && colors[i].r > 0.5f);
                pinned[i] = isPin ? 1f : 0f;
            }

            var faces = new uint[F * 4];
            var faceDmInv = new Vector4[F];
            var faceArea = new float[F];
            var adj = new HashSet<int>[N];
            for (int i = 0; i < N; i++) adj[i] = new HashSet<int> { i };

            var edgeMap = new Dictionary<long, List<(int opp, float area, int lo, int hi)>>();

            for (int fi = 0; fi < F; fi++)
            {
                int i0 = tris[fi * 3 + 0], i1 = tris[fi * 3 + 1], i2 = tris[fi * 3 + 2];
                faces[fi * 4 + 0] = (uint)i0;
                faces[fi * 4 + 1] = (uint)i1;
                faces[fi * 4 + 2] = (uint)i2;
                faces[fi * 4 + 3] = 0u;

                Vector3 a = worldVerts[i1] - worldVerts[i0];
                Vector3 b = worldVerts[i2] - worldVerts[i0];
                float l1 = a.magnitude;
                Vector3 u1 = l1 > 1e-8f ? a / l1 : Vector3.right;
                float proj = Vector3.Dot(b, u1);
                float h = (b - proj * u1).magnitude;
                float area = 0.5f * l1 * h;
                faceArea[fi] = area;

                if (l1 > 1e-8f && h > 1e-8f)
                    faceDmInv[fi] = new Vector4(1f / l1, 0f, -proj / (l1 * h), 1f / h);

                float triMass = (density * area) / 3f;
                massAcc[i0] += triMass; massAcc[i1] += triMass; massAcc[i2] += triMass;

                int[] uArr = { i0, i1, i2 }, vArr = { i1, i2, i0 }, oArr = { i2, i0, i1 };
                for (int e = 0; e < 3; e++)
                {
                    int u = uArr[e], v = vArr[e], opp = oArr[e];
                    adj[u].Add(v); adj[v].Add(u);
                    int lo = Math.Min(u, v), hi = Math.Max(u, v);
                    long key = ((long)lo << 32) | (uint)hi;
                    if (!edgeMap.TryGetValue(key, out var list))
                    {
                        list = new List<(int, float, int, int)>(2);
                        edgeMap[key] = list;
                    }
                    list.Add((opp, area, lo, hi));
                }
            }

            float avgMass = 0f;
            for (int i = 0; i < N; i++) avgMass += massAcc[i];
            avgMass = Mathf.Max(avgMass / Mathf.Max(N, 1), 1e-4f);
            for (int i = 0; i < N; i++)
            {
                Vector3 p = worldVerts[i];
                positions[i] = new Vector4(p.x, p.y, p.z, Mathf.Max(massAcc[i], avgMass * 0.2f));
            }

            var hingesList = new List<uint>();
            var hingeWList = new List<float>();
            foreach (var list in edgeMap.Values)
            {
                if (list.Count == 2)
                {
                    var e0 = list[0]; var e1 = list[1];
                    float elen2 = (worldVerts[e0.hi] - worldVerts[e0.lo]).sqrMagnitude;
                    float w = bendingStiffness * (3f * elen2) / Mathf.Max(e0.area + e1.area, 1e-8f);
                    hingesList.Add((uint)e0.opp); hingesList.Add((uint)e1.opp);
                    hingesList.Add((uint)e0.lo);  hingesList.Add((uint)e0.hi);
                    hingeWList.Add(w);
                }
            }

            var csrRow = new uint[N + 1];
            var csrNbr = new List<uint>();
            for (int i = 0; i < N; i++)
            {
                csrRow[i] = (uint)csrNbr.Count;
                var sorted = new List<int>(adj[i]);
                sorted.Sort();
                foreach (int nb in sorted) csrNbr.Add((uint)nb);
            }
            csrRow[N] = (uint)csrNbr.Count;

            // Topology-agnostic BFS coarse clustering (~16 verts/cluster), then once more for the v3 super level
            BuildCoarseGraph(N, csrRow, csrNbr.ToArray(), targetClusterSize,
                out var clusterId, out var clusterInv, out var coarseRow, out var coarseNbr);
            BuildCoarseGraph(clusterInv.Length, coarseRow, coarseNbr, targetClusterSize,
                out var superId, out var superInv, out var superRow, out var superNbr);

            return new MeshTopologyData
            {
                Positions = positions,
                Pinned = pinned,
                Faces = faces,
                FaceDmInv = faceDmInv,
                FaceArea = faceArea,
                Hinges = hingesList.ToArray(),
                HingeWeights = hingeWList.ToArray(),
                CsrRowPtr = csrRow,
                CsrNeighbors = csrNbr.ToArray(),
                ClusterId = clusterId,
                ClusterInvSize = clusterInv,
                CoarseRowPtr = coarseRow,
                CoarseNeighbors = coarseNbr,
                SuperId = superId,
                SuperInvSize = superInv,
                SuperRowPtr = superRow,
                SuperNeighbors = superNbr,
            };
        }

        /// <summary>
        /// One BFS coarsening level: groups of up to <paramref name="targetSize"/> nodes, the cluster graph in CSR
        /// (each cluster lists itself plus its neighbours, sorted). Same algorithm as mesh.js buildCoarseGraph.
        /// </summary>
        public static void BuildCoarseGraph(int numNodes, uint[] rowPtr, uint[] neighbors, int targetSize,
            out uint[] clusterId, out float[] clusterInvSize, out uint[] coarseRowPtr, out uint[] coarseNeighbors)
        {
            clusterId = new uint[numNodes];
            for (int i = 0; i < numNodes; i++) clusterId[i] = uint.MaxValue;
            var sizes = new List<int>();
            var q = new Queue<int>();
            for (int seed = 0; seed < numNodes; seed++)
            {
                if (clusterId[seed] != uint.MaxValue) continue;
                uint cid = (uint)sizes.Count;
                clusterId[seed] = cid;
                q.Clear(); q.Enqueue(seed);
                int sz = 1;
                while (q.Count > 0 && sz < targetSize)
                {
                    int u = q.Dequeue();
                    for (uint k = rowPtr[u]; k < rowPtr[u + 1] && sz < targetSize; k++)
                    {
                        int nb = (int)neighbors[(int)k];
                        if (clusterId[nb] == uint.MaxValue) { clusterId[nb] = cid; q.Enqueue(nb); sz++; }
                    }
                }
                sizes.Add(sz);
            }

            int C = sizes.Count;
            clusterInvSize = new float[C];
            var cAdj = new HashSet<int>[C];
            for (int c = 0; c < C; c++) { clusterInvSize[c] = 1f / Mathf.Max(sizes[c], 1); cAdj[c] = new HashSet<int> { c }; }
            for (int u = 0; u < numNodes; u++)
            {
                int cu = (int)clusterId[u];
                for (uint k = rowPtr[u]; k < rowPtr[u + 1]; k++)
                {
                    int cv = (int)clusterId[neighbors[(int)k]];
                    cAdj[cu].Add(cv); cAdj[cv].Add(cu);
                }
            }
            coarseRowPtr = new uint[C + 1];
            var nbr = new List<uint>();
            for (int c = 0; c < C; c++)
            {
                coarseRowPtr[c] = (uint)nbr.Count;
                var sorted = new List<int>(cAdj[c]);
                sorted.Sort();
                foreach (int nb in sorted) nbr.Add((uint)nb);
            }
            coarseRowPtr[C] = (uint)nbr.Count;
            coarseNeighbors = nbr.ToArray();
        }
    }
}
