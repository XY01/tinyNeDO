// Lit URP shader for a TinyNedoCloth mesh: positions and normals come from the solver's GPU buffers (world space).
// Two-sided PBR with main light + shadows (receives and casts), additional lights, Forward+. Checker albedo from UV,
// blue and orange by default (colour-blind safe). No DepthNormals pass: SSAO ignores the cloth.
Shader "TinyNedo/ClothLit"
{
    Properties
    {
        _ColorA("Colour A", Color) = (0.2, 0.45, 0.95, 1)
        _ColorB("Colour B", Color) = (1, 0.6, 0.1, 1)
        _Checks("Checker count", Float) = 16
        _Smoothness("Smoothness", Range(0, 1)) = 0.35
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" "RenderPipeline"="UniversalPipeline" "Queue"="Geometry" }

        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        #include "Packages/com.wrongnebula.tinynedo/Runtime/Shaders/TinyNedo.hlsl"
        CBUFFER_START(UnityPerMaterial)
            float4 _ColorA; float4 _ColorB; float _Checks; float _Smoothness;
        CBUFFER_END
        ENDHLSL

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode"="UniversalForward" }
            Cull Off
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS_VERTEX _ADDITIONAL_LIGHTS
            #pragma multi_compile _ _FORWARD_PLUS
            #pragma multi_compile_fragment _ _SHADOWS_SOFT
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            struct A { uint vid : SV_VertexID; float2 uv : TEXCOORD0; };
            struct V { float4 pcs : SV_POSITION; float3 pws : TEXCOORD0; float3 nws : TEXCOORD1; float2 uv : TEXCOORD2; };

            V vert(A i)
            {
                V o;
                o.pws = TinyNedoPositionWS(i.vid);
                o.nws = TinyNedoNormalWS(i.vid);
                o.pcs = TransformWorldToHClip(o.pws);
                o.uv = i.uv;
                return o;
            }

            half4 frag(V i) : SV_Target
            {
                float3 viewDir = GetWorldSpaceNormalizeViewDir(i.pws);
                float3 n = normalize(i.nws);
                if (dot(n, viewDir) < 0) n = -n; // two-sided: light the side the camera sees

                float2 g = floor(i.uv * _Checks);
                float chk = fmod(g.x + g.y, 2.0);

                SurfaceData s = (SurfaceData)0;
                s.albedo = lerp(_ColorA.rgb, _ColorB.rgb, chk);
                s.smoothness = _Smoothness;
                s.occlusion = 1;
                s.alpha = 1;
                s.normalTS = float3(0, 0, 1);

                InputData d = (InputData)0;
                d.positionWS = i.pws;
                d.positionCS = i.pcs;
                d.normalWS = n;
                d.viewDirectionWS = viewDir;
                d.shadowCoord = TransformWorldToShadowCoord(i.pws);
                d.bakedGI = SampleSH(n);
                d.normalizedScreenSpaceUV = GetNormalizedScreenSpaceUV(i.pcs);
                d.shadowMask = half4(1, 1, 1, 1);
                return UniversalFragmentPBR(d, s);
            }
            ENDHLSL
        }

        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode"="ShadowCaster" }
            ZWrite On ZTest LEqual ColorMask 0 Cull Off
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"

            float3 _LightDirection;
            float3 _LightPosition;

            float4 vert(uint vid : SV_VertexID) : SV_POSITION
            {
                float3 pws = TinyNedoPositionWS(vid);
                float3 nws = TinyNedoNormalWS(vid);
            #if _CASTING_PUNCTUAL_LIGHT_SHADOW
                float3 lightDir = normalize(_LightPosition - pws);
            #else
                float3 lightDir = _LightDirection;
            #endif
                float4 pcs = TransformWorldToHClip(ApplyShadowBias(pws, nws, lightDir));
            #if UNITY_REVERSED_Z
                pcs.z = min(pcs.z, UNITY_NEAR_CLIP_VALUE);
            #else
                pcs.z = max(pcs.z, UNITY_NEAR_CLIP_VALUE);
            #endif
                return pcs;
            }
            half4 frag() : SV_Target { return 0; }
            ENDHLSL
        }

        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode"="DepthOnly" }
            ZWrite On ColorMask R Cull Off
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag
            float4 vert(uint vid : SV_VertexID) : SV_POSITION { return TransformWorldToHClip(TinyNedoPositionWS(vid)); }
            half frag() : SV_Target { return 0; }
            ENDHLSL
        }
    }
}
