struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    light_dir: vec4<f32>,
    light_color: vec4<f32>,
    ambient_color: vec4<f32>,
    hdri_params: vec4<f32>, // x = yaw_rad, y = exposure, z = has_hdri (0 or 1), w = unused
};

struct MaterialUniform {
    base_color: vec4<f32>,
    roughness_sss: vec4<f32>, // x = roughness, y = sss_wrap, z = is_cavity, w = has_albedo_tex
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var hdri_tex: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;
@group(0) @binding(3) var shadow_map: texture_depth_2d;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var<uniform> mat: MaterialUniform;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

const PI: f32 = 3.14159265359;
const SHADOW_TEXEL: f32 = 1.0 / 1024.0;

fn sample_equirect(dir: vec3<f32>) -> vec3<f32> {
    if cam.hdri_params.z < 0.5 {
        let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
        return mix(vec3<f32>(0.08, 0.09, 0.11), vec3<f32>(0.28, 0.31, 0.36), t);
    }
    let yaw = cam.hdri_params.x;
    let cy = cos(yaw);
    let sy = sin(yaw);
    let d = normalize(vec3<f32>(dir.x * cy - dir.z * sy, dir.y, dir.x * sy + dir.z * cy));
    let u = fract(atan2(d.z, d.x) / (2.0 * PI) + 0.5);
    let v = clamp(acos(clamp(d.y, -1.0, 1.0)) / PI, 0.001, 0.999);
    let rgb = textureSampleLevel(hdri_tex, tex_sampler, vec2<f32>(u, v), 0.0).rgb;
    return rgb * cam.hdri_params.y;
}

fn sample_shadow_pcf(world_pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    // Normal-offset bias reduces shadow acne on curved facial geometry
    let biased_pos = world_pos + normal * 0.0018;
    let light_clip = cam.light_view_proj * vec4<f32>(biased_pos, 1.0);
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0 {
        return 1.0;
    }
    let cmp_z = ndc.z - 0.0015;
    var acc = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let offset = vec2<f32>(f32(dx), f32(dy)) * SHADOW_TEXEL;
            acc = acc + textureSampleCompare(shadow_map, shadow_sampler, uv + offset, cmp_z);
        }
    }
    return acc / 9.0;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Shadow depth pass
@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4<f32> {
    return cam.light_view_proj * vec4<f32>(in.position, 1.0);
}

// Full-screen skybox pass
struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: SkyOut;
    let p = pos[vid];
    out.clip_pos = vec4<f32>(p, 0.9999, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let world_far = cam.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(world_far.xyz / world_far.w - cam.cam_pos.xyz);
    let col = aces_tonemap(sample_equirect(dir));
    return vec4<f32>(col, 1.0);
}

// Mesh PBR + PCF shadow + soft skin SSS + oral-cavity AO pass
@vertex
fn vs_mesh(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.world_pos = in.position;
    out.world_normal = normalize(in.normal);
    out.uv = in.uv;
    out.clip_pos = cam.view_proj * vec4<f32>(in.position, 1.0);
    return out;
}

@fragment
fn fs_mesh(in: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.world_normal);
    if !front_facing {
        n = -n;
    }
    let v = normalize(cam.cam_pos.xyz - in.world_pos);
    let l = normalize(cam.light_dir.xyz);
    let h = normalize(l + v);

    var albedo = mat.base_color.rgb;
    if mat.roughness_sss.w > 0.5 {
        let tex_col = textureSample(albedo_tex, tex_sampler, vec2<f32>(in.uv.x, 1.0 - in.uv.y)).rgb;
        albedo = albedo * tex_col;
    }

    let roughness = clamp(mat.roughness_sss.x, 0.06, 0.98);
    let sss_wrap = mat.roughness_sss.y;
    let shadow = sample_shadow_pcf(in.world_pos, n);

    // Oral-cavity / interior darkening: back-facing interior walls & shadowed crevices receive strong AO
    let cavity_ao = select(0.18, 1.0, front_facing) * select(1.0, 0.35, mat.roughness_sss.z > 0.5);
    let ambient_occ = cavity_ao * (0.45 + 0.55 * shadow);

    // Wrapped diffuse for soft skin subsurface scattering
    let ndotl = dot(n, l);
    let wrap_diff = clamp((ndotl + sss_wrap) / (1.0 + sss_wrap), 0.0, 1.0);
    let sss_tint = vec3<f32>(1.0, 0.62, 0.48) * clamp(1.0 - abs(ndotl), 0.0, 1.0) * sss_wrap * 0.25;

    // GGX specular highlight
    let ndoth = max(dot(n, h), 0.0);
    let a2 = roughness * roughness * roughness * roughness;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (PI * denom * denom + 1e-5);
    let f0 = vec3<f32>(0.04);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    let spec = d_ggx * fresnel * max(ndotl, 0.0) * 0.28;

    // Approximate IBL from HDRI environment
    let env_diff = sample_equirect(n) * 0.65 + sample_equirect(vec3<f32>(0.0, 1.0, 0.0)) * 0.20;
    let refl_dir = reflect(-v, n);
    let env_spec = sample_equirect(refl_dir) * fresnel * (1.0 - roughness) * 0.45;

    let direct = (albedo * (wrap_diff + sss_tint) + spec) * cam.light_color.rgb * shadow * cavity_ao;
    let ambient = (albedo * (env_diff * 0.55 + cam.ambient_color.rgb * 0.25) + env_spec) * ambient_occ;

    let color = aces_tonemap(direct + ambient);
    return vec4<f32>(color, 1.0);
}
