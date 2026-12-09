# tinyNeDO for Unity (UPM package, fork 0.3.0)

GPU neural cloth for Unity compute shaders. Positions and normals stay on the GPU (no readback) and are read by the
vertex shader. Tested on DX12 and Vulkan (Unity 6000.4, URP 17, RTX 4070 Laptop). See `CHANGES.md` for what differs from
upstream 0.2.0.

## Setup
1. Package Manager, **Add package from disk**, pick this folder's `package.json` (or add a `file:` / git URL line to `manifest.json`).
   URP is a dependency (the lit shader); the compute side needs nothing else.
2. Copy `weights/tiny_nedo_v2_w32.f16.bin` (22,544 B) and/or `weights/tiny_nedo_v3_w32.f16.bin` (26,768 B) into `Assets/`
   renamed to `.bytes` so Unity imports them as `TextAsset`s.
3. Put `TinyNedoCloth` on an object with `MeshFilter` + `MeshRenderer`. Assign the weights and the four compute shaders from
   `Runtime/Shaders/`: `TinyNedoV2`, `TinyNedoPhysics`, `TinyNedoNormals`, and `TinyNedoV3Super` (only used with v3 weights).
4. Material: shader `TinyNedo/ClothLit`. Paint **vertex colour red > 0.5** on the vertices to pin.
5. Drive time: tick `stepInFixedUpdate`, or call `cloth.Step(dt)` from your own clock.

## API
- `TinyNedoCloth` (thin MonoBehaviour): `Initialize()`, `Rebuild()`, `Step(float dt)`, `Dispose()`, `Positions`, `Normals`.
  `initializeOnStart` (default on) just calls `Initialize()` from `Start`. Rebuild after changing mesh, transform, pins,
  colliders or weights.
- `TinyNedoSolver` (plain class, no GameObject): `new TinyNedoSolver(shaders, weightBytes, topology, useSuperLevel)`,
  `SetCapsules`, `SetPinTargets`, `Step(dt, settings)`, `Positions`, `Normals`, `Dispose`. `TinyNedoMeshBuilder.BuildFromUnityMesh`
  makes the topology.
- `TinyNedoSettings`: substeps, iterations, gravity, damping, stretch, wind, anisotropy, floor. Plain values, read each step.

## Spaces
The solver, its buffers and everything the shaders read are **world space**. `TinyNedoCloth.meshSpace`
only says how to read the rest mesh: `Local` (default) bakes the transform in at `Initialize`, `World` takes the vertices as
they are. Gravity, wind, floor, capsules and pin targets are world space. Moving the GameObject later does nothing until
`Rebuild()`. Shaders must not apply the object matrix to `_TinyNedoPositions`.
Render bounds are set from the rest-pose world AABB grown by `boundsPadding` (default 1x its largest side), so the cloth is
not culled while it swings. A cloth that travels further than that needs a bigger padding.

## Shaders
- `TinyNedo/ClothLit`: URP lit, two-sided, shadows (casts and receives), additional lights, Forward+. No DepthNormals pass
  (SSAO ignores it).
- `TinyNedo.hlsl`: `_TinyNedoPositions`, `_TinyNedoNormals`, `TinyNedoPositionWS(vid)`, `TinyNedoNormalWS(vid)`, and
  `TinyNedoVertex_float` for a Shader Graph Custom Function node (File mode, name `TinyNedoVertex`): inputs Vertex ID,
  Position, Normal Vector; outputs object-space Position and Normal for the Vertex stage. The HLSL compiles in the lit shader's
  include chain; the node itself was not built in a graph here.

## Limits
Capsule colliders only (max 32, spheres = short capsules), no self-collision, no mesh/SDF collider. The mesh must be a
manifold triangle mesh. `ReadbackPositions` exists for tests and stalls the GPU. v3 needs the v3 weights; v3 weights with
`useSuperLevel` off run as v2.
