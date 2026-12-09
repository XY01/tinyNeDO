// Shared shader access to the solver output. The solver binds both buffers through a MaterialPropertyBlock.
// Both are WORLD space, one float4 per mesh vertex (xyz used). Do not apply the object matrix to them.
#ifndef TINYNEDO_INCLUDED
#define TINYNEDO_INCLUDED

StructuredBuffer<float4> _TinyNedoPositions;
StructuredBuffer<float4> _TinyNedoNormals;

float3 TinyNedoPositionWS(uint vertexId) { return _TinyNedoPositions[vertexId].xyz; }
float3 TinyNedoNormalWS(uint vertexId) { return _TinyNedoNormals[vertexId].xyz; }

// Shader Graph: Custom Function node, Type = File, Name = TinyNedoVertex, this file. Inputs: VertexID (Float, from the
// Vertex ID node), InPosition (Vector3, Position node, Object space), InNormal (Vector3, Normal Vector node, Object space).
// Outputs: Position and Normal in OBJECT space (Shader Graph's vertex outputs are object space); wire them to the
// Vertex stage Position and Normal. The preview window shows the undeformed mesh because there is no buffer there.
void TinyNedoVertex_float(float VertexID, float3 InPosition, float3 InNormal, out float3 Position, out float3 Normal)
{
#if defined(SHADERGRAPH_PREVIEW)
    Position = InPosition;
    Normal = InNormal;
#else
    uint vid = (uint)(VertexID + 0.5);
    Position = TransformWorldToObject(TinyNedoPositionWS(vid));
    Normal = TransformWorldToObjectNormal(TinyNedoNormalWS(vid));
#endif
}

#endif
