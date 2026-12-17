use std::collections::HashMap;

use glam::{EulerRot, Mat4, Quat, Vec3};
use openriglogic::{DnaReader, RigInstance, RotationUnit};

use crate::schema::BLENDSHAPE_COUNT;

/// Mapping from VivaFace's 55-dim ARKit+Tongue layout to MetaHuman `CTRL_expressions_*` raw controls.
pub const ARKIT55_TO_RIGLOGIC_RAW: [&[&str]; BLENDSHAPE_COUNT] = [
    &["CTRL_expressions_browDownL"],
    &["CTRL_expressions_browDownR"],
    &["CTRL_expressions_browRaiseInL", "CTRL_expressions_browRaiseInR"],
    &["CTRL_expressions_browRaiseOuterL"],
    &["CTRL_expressions_browRaiseOuterR"],
    &["CTRL_expressions_mouthCheekBlowL", "CTRL_expressions_mouthCheekBlowR"],
    &["CTRL_expressions_eyeCheekRaiseL"],
    &["CTRL_expressions_eyeCheekRaiseR"],
    &["CTRL_expressions_eyeBlinkL"],
    &["CTRL_expressions_eyeBlinkR"],
    &["CTRL_expressions_eyeLookDownL"],
    &["CTRL_expressions_eyeLookDownR"],
    &["CTRL_expressions_eyeLookRightL"],
    &["CTRL_expressions_eyeLookLeftR"],
    &["CTRL_expressions_eyeLookLeftL"],
    &["CTRL_expressions_eyeLookRightR"],
    &["CTRL_expressions_eyeLookUpL"],
    &["CTRL_expressions_eyeLookUpR"],
    &["CTRL_expressions_eyeSquintInnerL"],
    &["CTRL_expressions_eyeSquintInnerR"],
    &["CTRL_expressions_eyeWidenL"],
    &["CTRL_expressions_eyeWidenR"],
    &["CTRL_expressions_jawFwd"],
    &["CTRL_expressions_jawLeft"],
    &["CTRL_expressions_jawOpen"],
    &["CTRL_expressions_jawRight"],
    &[
        "CTRL_expressions_mouthLipsTogetherUL",
        "CTRL_expressions_mouthLipsTogetherUR",
        "CTRL_expressions_mouthLipsTogetherDL",
        "CTRL_expressions_mouthLipsTogetherDR",
    ],
    &["CTRL_expressions_mouthDimpleL"],
    &["CTRL_expressions_mouthDimpleR"],
    &["CTRL_expressions_mouthCornerDepressL"],
    &["CTRL_expressions_mouthCornerDepressR"],
    &[
        "CTRL_expressions_mouthFunnelUL",
        "CTRL_expressions_mouthFunnelUR",
        "CTRL_expressions_mouthFunnelDL",
        "CTRL_expressions_mouthFunnelDR",
    ],
    &["CTRL_expressions_mouthLeft"],
    &["CTRL_expressions_mouthLowerLipDepressL"],
    &["CTRL_expressions_mouthLowerLipDepressR"],
    &["CTRL_expressions_mouthPressUL", "CTRL_expressions_mouthPressDL"],
    &["CTRL_expressions_mouthPressUR", "CTRL_expressions_mouthPressDR"],
    &[
        "CTRL_expressions_mouthLipsPurseUL",
        "CTRL_expressions_mouthLipsPurseUR",
        "CTRL_expressions_mouthLipsPurseDL",
        "CTRL_expressions_mouthLipsPurseDR",
    ],
    &["CTRL_expressions_mouthRight"],
    &["CTRL_expressions_mouthLipsTowardDL", "CTRL_expressions_mouthLipsTowardDR"],
    &["CTRL_expressions_mouthLipsTowardUL", "CTRL_expressions_mouthLipsTowardUR"],
    &["CTRL_expressions_mouthChinRaiseDL", "CTRL_expressions_mouthChinRaiseDR"],
    &["CTRL_expressions_mouthChinRaiseUL", "CTRL_expressions_mouthChinRaiseUR"],
    &["CTRL_expressions_mouthCornerPullL"],
    &["CTRL_expressions_mouthCornerPullR"],
    &["CTRL_expressions_mouthStretchL"],
    &["CTRL_expressions_mouthStretchR"],
    &["CTRL_expressions_mouthUpperLipRaiseL"],
    &["CTRL_expressions_mouthUpperLipRaiseR"],
    &["CTRL_expressions_noseWrinkleL"],
    &["CTRL_expressions_noseWrinkleR"],
    &["CTRL_expressions_tongueOut"],
    &["CTRL_expressions_tongueUp"],
    &["CTRL_expressions_tongueLeft"],
    &["CTRL_expressions_tongueRight"],
];

fn norm_ctrl(s: &str) -> String {
    s.trim().replace('.', "_").to_ascii_lowercase()
}

pub struct Arkit55RigMapper {
    targets: [Vec<u16>; BLENDSHAPE_COUNT],
}

impl Arkit55RigMapper {
    pub fn from_dna(dna: &DnaReader) -> Self {
        let mut lookup: HashMap<String, u16> = HashMap::new();
        for idx in 0..dna.raw_control_count() {
            let norm = norm_ctrl(dna.raw_control_name(idx));
            lookup.insert(norm.clone(), idx);
            if let Some(short) = norm.strip_prefix("ctrl_expressions_") {
                lookup.entry(short.to_string()).or_insert(idx);
            }
        }
        let mut targets: [Vec<u16>; BLENDSHAPE_COUNT] = std::array::from_fn(|_| Vec::new());
        for (i, names) in ARKIT55_TO_RIGLOGIC_RAW.iter().enumerate() {
            for &rn in *names {
                let norm = norm_ctrl(rn);
                let found = lookup.get(&norm).copied().or_else(|| {
                    norm.strip_prefix("ctrl_expressions_")
                        .and_then(|s| lookup.get(s).copied())
                });
                if let Some(idx) = found {
                    targets[i].push(idx);
                }
            }
        }
        Self { targets }
    }

    pub fn apply(&self, inst: &mut RigInstance, weights: &[f32; BLENDSHAPE_COUNT]) {
        inst.reset_raw_controls();
        for (i, ctrl_indices) in self.targets.iter().enumerate() {
            let v = weights[i].clamp(0.0, 1.0);
            if v <= 1e-6 {
                continue;
            }
            for &c in ctrl_indices {
                let prev = inst.raw_control(c);
                if v > prev {
                    inst.set_raw_control(c, v);
                }
            }
        }
    }
}

/// Precomputed DNA skeleton hierarchy for fast CPU FK & LBS skinning in `glam`.
pub struct DnaSkeleton {
    pub parents: Vec<u16>,
    pub topo_order: Vec<usize>,
    pub neutral_t: Vec<Vec3>,
    pub neutral_r_rad: Vec<Vec3>,
    pub bind_world: Vec<Mat4>,
    pub inv_bind_world: Vec<Mat4>,
    pub rot_scale: f32,
}

fn topo_sort(parents: &[u16]) -> Vec<usize> {
    let n = parents.len();
    let mut state = vec![0u8; n];
    let mut order = Vec::with_capacity(n);

    fn dfs(j: usize, parents: &[u16], state: &mut [u8], order: &mut Vec<usize>) {
        if state[j] != 0 {
            return;
        }
        state[j] = 1;
        let p = parents[j] as usize;
        if p < parents.len() && p != j {
            dfs(p, parents, state, order);
        }
        state[j] = 2;
        order.push(j);
    }

    for i in 0..n {
        dfs(i, parents, &mut state, &mut order);
    }
    order
}

impl DnaSkeleton {
    pub fn from_dna(dna: &DnaReader) -> Self {
        let j_count = dna.joint_count() as usize;
        let rot_scale = match dna.rotation_unit() {
            RotationUnit::Degrees => std::f32::consts::PI / 180.0,
            RotationUnit::Radians => 1.0,
        };
        let mut parents = Vec::with_capacity(j_count);
        let mut neutral_t = Vec::with_capacity(j_count);
        let mut neutral_r_rad = Vec::with_capacity(j_count);
        for j in 0..j_count {
            parents.push(dna.joint_parent_index(j as u16));
            let t = dna.neutral_joint_translation(j as u16);
            let r = dna.neutral_joint_rotation(j as u16);
            neutral_t.push(Vec3::from_array(t));
            neutral_r_rad.push(Vec3::new(
                r[0] * rot_scale,
                r[1] * rot_scale,
                r[2] * rot_scale,
            ));
        }
        let topo_order = topo_sort(&parents);
        let mut bind_world = vec![Mat4::IDENTITY; j_count];
        let mut inv_bind_world = vec![Mat4::IDENTITY; j_count];
        for &j in &topo_order {
            let r = neutral_r_rad[j];
            let q = Quat::from_euler(EulerRot::ZYX, r.z, r.y, r.x);
            let local = Mat4::from_scale_rotation_translation(Vec3::ONE, q, neutral_t[j]);
            let p = parents[j] as usize;
            bind_world[j] = if p < j_count && p != j {
                bind_world[p] * local
            } else {
                local
            };
            inv_bind_world[j] = bind_world[j].inverse();
        }
        Self {
            parents,
            topo_order,
            neutral_t,
            neutral_r_rad,
            bind_world,
            inv_bind_world,
            rot_scale,
        }
    }

    /// Compute `M_world[j] * M_inv_bind[j]` for every joint from RigLogic's `joint_outputs`.
    pub fn compute_skin_matrices(&self, joint_outputs: &[f32]) -> Vec<Mat4> {
        let j_count = self.parents.len();
        if j_count == 0 || joint_outputs.is_empty() {
            return Vec::new();
        }
        let stride = joint_outputs.len() / j_count;
        let mut world = vec![Mat4::IDENTITY; j_count];
        for &j in &self.topo_order {
            let row = &joint_outputs[j * stride..(j + 1) * stride];
            let t = self.neutral_t[j] + Vec3::new(row[0], row[1], row[2]);
            let (q, s) = if stride == 10 {
                let nr = self.neutral_r_rad[j];
                let qn = Quat::from_euler(EulerRot::ZYX, nr.z, nr.y, nr.x);
                let qd = Quat::from_xyzw(row[3], row[4], row[5], row[6]).normalize();
                (qn * qd, Vec3::new(1.0 + row[7], 1.0 + row[8], 1.0 + row[9]))
            } else {
                let r = self.neutral_r_rad[j]
                    + Vec3::new(row[3], row[4], row[5]) * self.rot_scale;
                let q = Quat::from_euler(EulerRot::ZYX, r.z, r.y, r.x);
                (q, Vec3::new(1.0 + row[6], 1.0 + row[7], 1.0 + row[8]))
            };
            let local = Mat4::from_scale_rotation_translation(s, q, t);
            let p = self.parents[j] as usize;
            world[j] = if p < j_count && p != j {
                world[p] * local
            } else {
                local
            };
        }
        world
            .iter()
            .zip(self.inv_bind_world.iter())
            .map(|(&w, &ib)| w * ib)
            .collect()
    }
}
