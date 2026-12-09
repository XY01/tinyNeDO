# Changes from upstream (wrong-nebula/tinyNeDO `integrations/unity`, 0.2.0)

Modified in this fork (Apache-2.0 section 4(b)); LICENSE and NOTICE at the repo root are unchanged.

| Area | Upstream 0.2.0 | This fork 0.3.0 |
|---|---|---|
| Compiles as a package | No `.asmdef`, no `.meta` files | `TinyNedo.Runtime.asmdef`, `.meta` files committed |
| v3 | `TinyNedoV3Super.compute` shipped but never dispatched; v3 weights ran as v2 | Super-cluster graph built in `TinyNedoMeshBuilder`; the five kernels dispatch between Coarse1 and Coarse2 |
| Normals | Comment claims `_TinyNedoNormals`, not created | `TinyNedoNormals.compute` (clear / accumulate / normalize), buffer bound as `_TinyNedoNormals` |
| Per-step allocation | Two `int[]` per step (`BindAllBuffers`), full pin upload | Buffers bound once, private compute instances, uploads only when data changed; 0 B per step |
| Time | `FixedUpdate` + `Time.fixedDeltaTime` | `Step(float dt)`; optional `stepInFixedUpdate` |
| Structure | One 311-line MonoBehaviour | `TinyNedoSolver` (plain class) + thin `TinyNedoCloth` |
| Setup | In `Start` | `Initialize()` / `Rebuild()` (run from Start unless `initializeOnStart` is off) |
| Space | Baked world space, undocumented, bounds by hand | `TinyNedoSpace` (how the rest mesh is read); output always world space; bounds enlarged automatically |
| Capsules | Ignored transform scale; first-step velocity spike | Scale applied; previous centre seeded at Initialize |
| Shaders | none | `TinyNedoLit.shader` (URP, lit, shadows), `TinyNedo.hlsl` (+ Shader Graph custom function) |
