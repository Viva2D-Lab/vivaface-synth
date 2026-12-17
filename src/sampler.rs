use glam::{EulerRot, Mat3, Vec3};
use rand::Rng;

use crate::schema::BLENDSHAPE_COUNT;

pub const CAM_RIG: [(&str, f32, f32, f32); 5] = [
    ("cam0", 0.0, 0.0, 0.46),
    ("cam1", -32.0, 6.0, 0.48),
    ("cam2", 32.0, 6.0, 0.48),
    ("cam3", -58.0, 10.0, 0.50),
    ("cam4", 58.0, 10.0, 0.50),
];

/// Sample head-centric binocular gaze `[yaw_l, pitch_l, yaw_r, pitch_r]` (radians).
/// Includes 8% non-conjugate strabismus coverage.
pub fn sample_head_centric_gaze(rng: &mut impl Rng) -> [f32; 4] {
    if rng.gen::<f32>() < 0.08 {
        [
            rng.gen_range(-0.48..0.48),
            rng.gen_range(-0.30..0.30),
            rng.gen_range(-0.48..0.48),
            rng.gen_range(-0.30..0.30),
        ]
    } else {
        let y: f32 = rng.gen_range(-0.46..0.46);
        let p: f32 = rng.gen_range(-0.28..0.28);
        let conv: f32 = rng.gen_range(-0.04..0.06);
        let yl = (y + conv).clamp(-0.50, 0.50);
        let yr = (y - conv).clamp(-0.50, 0.50);
        let pl = (p + rng.gen_range(-0.02f32..0.02)).clamp(-0.34, 0.34);
        let pr = (p + rng.gen_range(-0.02f32..0.02)).clamp(-0.34, 0.34);
        [yl, pl, yr, pr]
    }
}

/// Sample a diverse 55-dim ARKit+Tongue expression vector coupled with `gaze`.
pub fn sample_expression_55(rng: &mut impl Rng, gaze: [f32; 4]) -> [f32; BLENDSHAPE_COUNT] {
    let mut v = [0.0f32; BLENDSHAPE_COUNT];

    let k = rng.gen_range(3..=9);
    for _ in 0..k {
        let idx = rng.gen_range(0..BLENDSHAPE_COUNT);
        // Skip EyeLook* (indices 10..18) so gaze controls them cleanly
        if !(10..18).contains(&idx) {
            v[idx] = rng.gen_range(0.10..0.95);
        }
    }

    // 25% bilateral closed/squint eyes; 25% unilateral wink
    let r_eye: f32 = rng.gen();
    if r_eye < 0.25 {
        let blink = rng.gen_range(0.75..1.0);
        v[8] = blink; // EyeBlinkLeft
        v[9] = (blink + rng.gen_range(-0.08..0.08)).clamp(0.0, 1.0); // EyeBlinkRight
        if rng.gen::<f32>() < 0.5 {
            v[18] = rng.gen_range(0.30..0.85); // EyeSquintLeft
            v[19] = rng.gen_range(0.30..0.85); // EyeSquintRight
        }
    } else if r_eye < 0.50 {
        if rng.gen::<bool>() {
            v[8] = rng.gen_range(0.82..1.0);
            v[9] = rng.gen_range(0.0..0.10);
        } else {
            v[9] = rng.gen_range(0.82..1.0);
            v[8] = rng.gen_range(0.0..0.10);
        }
    }

    // Extreme unilateral mouth pull
    if rng.gen::<f32>() < 0.22 {
        if rng.gen::<bool>() {
            v[29] = rng.gen_range(0.55..1.0); // MouthFrownLeft
            v[33] = rng.gen_range(0.45..1.0); // MouthLowerDownLeft
            v[45] = rng.gen_range(0.35..0.90); // MouthStretchLeft
            v[30] = 0.0;
            v[34] = 0.0;
            v[23] = rng.gen_range(0.20..0.75); // JawLeft
            v[25] = 0.0;
        } else {
            v[30] = rng.gen_range(0.55..1.0);
            v[34] = rng.gen_range(0.45..1.0);
            v[46] = rng.gen_range(0.35..0.90);
            v[29] = 0.0;
            v[33] = 0.0;
            v[25] = rng.gen_range(0.20..0.75);
            v[23] = 0.0;
        }
    }

    // Tongue-out coverage
    if rng.gen::<f32>() < 0.25 {
        v[24] = v[24].max(rng.gen_range(0.40..0.95)); // JawOpen
        v[51] = rng.gen_range(0.45..1.0); // TongueOut
        let extra = rng.gen_range(52..55);
        v[extra] = rng.gen_range(0.20..0.95);
    }

    // Tie EyeLook* to gaze
    let [yl, pl, yr, pr] = gaze;
    v[14] = (yl / 0.50).clamp(0.0, 1.0); // EyeLookOutLeft
    v[12] = (-yl / 0.50).clamp(0.0, 1.0); // EyeLookInLeft
    v[13] = (yr / 0.50).clamp(0.0, 1.0); // EyeLookInRight
    v[15] = (-yr / 0.50).clamp(0.0, 1.0); // EyeLookOutRight
    v[16] = (pl / 0.34).clamp(0.0, 1.0); // EyeLookUpLeft
    v[10] = (-pl / 0.34).clamp(0.0, 1.0); // EyeLookDownLeft
    v[17] = (pr / 0.34).clamp(0.0, 1.0); // EyeLookUpRight
    v[11] = (-pr / 0.34).clamp(0.0, 1.0); // EyeLookDownRight

    v
}

/// Sample head rotation matrix in Y-up right-handed world space (head faces +Z).
pub fn sample_head_rotation(rng: &mut impl Rng, neg_extreme: bool) -> Mat3 {
    let (yaw_deg, pitch_deg, roll_deg): (f32, f32, f32) = if neg_extreme {
        let sign = if rng.gen::<bool>() { 1.0 } else { -1.0 };
        (
            sign * rng.gen_range(85.0..180.0),
            rng.gen_range(-40.0..40.0),
            rng.gen_range(-25.0..25.0),
        )
    } else {
        (
            rng.gen_range(-42.0..42.0),
            rng.gen_range(-32.0..32.0),
            rng.gen_range(-30.0..30.0),
        )
    };
    Mat3::from_euler(
        EulerRot::YXZ,
        yaw_deg.to_radians(),
        pitch_deg.to_radians(),
        roll_deg.to_radians(),
    )
}

/// Compute canonical VivaFace OpenCV camera-frame `rot_mat` (frontal upright = Identity).
///
/// World space is Y-up RH with neutral head facing `+Z` (`+X` left-of-camera / image-right when
/// camera is at `+Z` looking at origin). OpenCV camera space is `+X` right, `+Y` down, `+Z` forward.
pub fn compute_canonical_rot_mat(r_head_world: Mat3, view_mat: glam::Mat4) -> [[f32; 3]; 3] {
    let r_cam_from_world = Mat3::from_mat4(view_mat);
    // OpenGL/wgpu view space (+X right, +Y up, -Z forward) -> OpenCV (+X right, +Y down, +Z forward)
    let gl_to_cv = Mat3::from_diagonal(Vec3::new(1.0, -1.0, -1.0));
    // Neutral head in world (+X right, +Y up, +Z toward camera) -> OpenCV canonical (+X right, +Y down, +Z away)
    let head_to_cv = Mat3::from_diagonal(Vec3::new(1.0, -1.0, -1.0));
    let r = gl_to_cv * r_cam_from_world * r_head_world * head_to_cv;
    [
        [r.x_axis.x, r.y_axis.x, r.z_axis.x],
        [r.x_axis.y, r.y_axis.y, r.z_axis.y],
        [r.x_axis.z, r.y_axis.z, r.z_axis.z],
    ]
}
