use glam::{EulerRot, Mat3, Vec3};
use rand::Rng;

use crate::renderer::{DrawCall, MaterialParams, Vertex};

fn push_box(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    half: Vec3,
    rot: Mat3,
    r_head: Mat3,
) {
    let corners = [
        Vec3::new(-half.x, -half.y, half.z),
        Vec3::new(half.x, -half.y, half.z),
        Vec3::new(half.x, half.y, half.z),
        Vec3::new(-half.x, half.y, half.z),
        Vec3::new(-half.x, -half.y, -half.z),
        Vec3::new(half.x, -half.y, -half.z),
        Vec3::new(half.x, half.y, -half.z),
        Vec3::new(-half.x, half.y, -half.z),
    ];
    let faces = [
        ([0, 1, 2, 3], Vec3::Z),
        ([5, 4, 7, 6], -Vec3::Z),
        ([4, 0, 3, 7], -Vec3::X),
        ([1, 5, 6, 2], Vec3::X),
        ([3, 2, 6, 7], Vec3::Y),
        ([4, 5, 1, 0], -Vec3::Y),
    ];
    for (f, n_local) in faces {
        let base = verts.len() as u32;
        let wn = (r_head * (rot * n_local)).normalize_or_zero();
        for &ci in &f {
            let p = r_head * (center + rot * corners[ci]);
            verts.push(Vertex {
                position: p.to_array(),
                normal: wn.to_array(),
                uv: [0.5, 0.5],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn push_ellipsoid(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    radii: Vec3,
    rot: Mat3,
    r_head: Mat3,
    stacks: u32,
    slices: u32,
) {
    let base = verts.len() as u32;
    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let phi = v * std::f32::consts::PI;
        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            let theta = u * std::f32::consts::TAU;
            let dir = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            let local = center + rot * (dir * radii);
            let wp = r_head * local;
            let wn = (r_head * (rot * dir)).normalize_or_zero();
            verts.push(Vertex {
                position: wp.to_array(),
                normal: wn.to_array(),
                uv: [u, v],
            });
        }
    }
    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = base + i * stride + j;
            let b = a + 1;
            let c = base + (i + 1) * stride + j;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
}

/// Generate procedural 3D eyeglasses (frames + bridge + temples) around eye level (~+0.025m Y, +0.095m Z).
pub fn make_glasses_occluder(rng: &mut dyn rand::RngCore, r_head: Mat3) -> Vec<DrawCall> {
    let eye_y = rng.gen_range(0.015..0.032f32);
    let front_z = rng.gen_range(0.092..0.106f32);
    let half_w = rng.gen_range(0.020..0.026f32);
    let half_h = rng.gen_range(0.014..0.020f32);
    let eye_x = rng.gen_range(0.030..0.036f32);
    let thick = rng.gen_range(0.0022..0.0042f32);
    let depth = 0.003;

    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let id = Mat3::IDENTITY;

    for sign in [-1.0f32, 1.0] {
        let cx = sign * eye_x;
        // Top, bottom, inner, outer rim bars
        push_box(
            &mut verts,
            &mut indices,
            Vec3::new(cx, eye_y + half_h, front_z),
            Vec3::new(half_w + thick, thick, depth),
            id,
            r_head,
        );
        push_box(
            &mut verts,
            &mut indices,
            Vec3::new(cx, eye_y - half_h, front_z),
            Vec3::new(half_w + thick, thick, depth),
            id,
            r_head,
        );
        push_box(
            &mut verts,
            &mut indices,
            Vec3::new(cx - half_w, eye_y, front_z),
            Vec3::new(thick, half_h, depth),
            id,
            r_head,
        );
        push_box(
            &mut verts,
            &mut indices,
            Vec3::new(cx + half_w, eye_y, front_z),
            Vec3::new(thick, half_h, depth),
            id,
            r_head,
        );
        // Temple arm extending back toward ears
        push_box(
            &mut verts,
            &mut indices,
            Vec3::new(sign * (eye_x + half_w + thick), eye_y + half_h * 0.35, front_z - 0.055),
            Vec3::new(thick * 0.9, thick * 1.1, 0.055),
            id,
            r_head,
        );
    }
    // Nose bridge
    push_box(
        &mut verts,
        &mut indices,
        Vec3::new(0.0, eye_y + half_h * 0.25, front_z),
        Vec3::new((eye_x - half_w).max(0.006), thick, depth),
        id,
        r_head,
    );

    let palette: [[f32; 3]; 4] = [
        [0.05, 0.05, 0.06], // matte black
        [0.18, 0.12, 0.08], // tortoise brown
        [0.55, 0.56, 0.60], // titanium silver
        [0.62, 0.52, 0.30], // brushed gold
    ];
    let frame_col = palette[rng.gen_range(0..palette.len())];

    vec![DrawCall {
        vertices: verts,
        indices,
        material: MaterialParams {
            base_color: frame_col,
            roughness: rng.gen_range(0.18..0.45),
            sss_wrap: 0.0,
            albedo_tex_id: None,
            is_cavity: false,
        },
    }]
}

/// Generate a curved 3D lower-face surgical/KN95 mask occluder.
pub fn make_mask_occluder(rng: &mut dyn rand::RngCore, r_head: Mat3) -> DrawCall {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let rows = 10u32;
    let cols = 16u32;
    let radius_x = rng.gen_range(0.068..0.078f32);
    let radius_z = rng.gen_range(0.095..0.106f32);
    let y_bot = rng.gen_range(-0.108..-0.092f32);
    let y_top = rng.gen_range(-0.002..0.012f32);

    for i in 0..=rows {
        let v = i as f32 / rows as f32;
        let y = y_bot + v * (y_top - y_bot);
        // Slight nose-bridge peak at top center
        for j in 0..=cols {
            let u = j as f32 / cols as f32;
            let ang = (u - 0.5) * 1.85; // ~±53 deg wrap
            let nose_bump = (1.0 - (u - 0.5).abs() * 2.0).max(0.0) * v * 0.012;
            let local = Vec3::new(
                ang.sin() * radius_x,
                y,
                ang.cos() * radius_z + nose_bump,
            );
            let n_local = Vec3::new(ang.sin(), (v - 0.5) * 0.25, ang.cos()).normalize();
            verts.push(Vertex {
                position: (r_head * local).to_array(),
                normal: (r_head * n_local).normalize_or_zero().to_array(),
                uv: [u, v],
            });
        }
    }
    let stride = cols + 1;
    for i in 0..rows {
        for j in 0..cols {
            let a = i * stride + j;
            let b = a + 1;
            let c = (i + 1) * stride + j;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    let palette: [[f32; 3]; 4] = [
        [0.45, 0.72, 0.88], // surgical blue
        [0.92, 0.93, 0.94], // white KN95
        [0.09, 0.09, 0.10], // black
        [0.78, 0.76, 0.74], // light gray
    ];
    let col = palette[rng.gen_range(0..palette.len())];

    DrawCall {
        vertices: verts,
        indices,
        material: MaterialParams {
            base_color: col,
            roughness: 0.78,
            sss_wrap: 0.05,
            albedo_tex_id: None,
            is_cavity: false,
        },
    }
}

/// Generate a 3D skin-tone hand/fist occluder resting near chin, mouth, or cheek.
pub fn make_hand_occluder(
    rng: &mut dyn rand::RngCore,
    r_head: Mat3,
    skin_color: [f32; 3],
) -> DrawCall {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    let center = Vec3::new(
        rng.gen_range(-0.045..0.045f32),
        rng.gen_range(-0.088..-0.025f32),
        rng.gen_range(0.088..0.112f32),
    );
    let rot = Mat3::from_euler(
        EulerRot::YXZ,
        rng.gen_range(-0.35..0.35f32),
        rng.gen_range(-0.25..0.25f32),
        rng.gen_range(-0.35..0.35f32),
    );
    // Palm + 4 curled finger lobes
    push_ellipsoid(
        &mut verts,
        &mut indices,
        center,
        Vec3::new(0.036, 0.030, 0.022),
        rot,
        r_head,
        10,
        14,
    );
    for f in 0..4 {
        let ox = (f as f32 - 1.5) * 0.016;
        push_ellipsoid(
            &mut verts,
            &mut indices,
            center + rot * Vec3::new(ox, 0.022, 0.008),
            Vec3::new(0.009, 0.022, 0.010),
            rot,
            r_head,
            8,
            10,
        );
    }

    DrawCall {
        vertices: verts,
        indices,
        material: MaterialParams {
            base_color: skin_color,
            roughness: rng.gen_range(0.42..0.60),
            sss_wrap: 0.28,
            albedo_tex_id: None,
            is_cavity: false,
        },
    }
}
