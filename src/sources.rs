use std::collections::HashMap;
use std::path::Path;

use glam::{Mat3, Vec3};
use ict_facekit::FaceModel;
use openriglogic::{Configuration, DataLayer, DnaReader, RigInstance, RigLogic};
use rand::Rng;

use crate::arkit_riglogic::{Arkit55RigMapper, DnaSkeleton};
use crate::renderer::{DrawCall, MaterialParams, Vertex};
use crate::schema::{BLENDSHAPE_55_NAMES, BLENDSHAPE_COUNT};

/// Evaluated posed meshes ready for the wgpu renderer.
pub struct PosedScene {
    pub draw_calls: Vec<DrawCall>,
    /// Primary head mesh vertices in world space (for landmark projection).
    pub head_world_verts: Vec<Vec3>,
    pub skin_color: [f32; 3],
    pub has_bs: bool,
    pub has_gaze: bool,
}

/// Unified interface implemented by ICT-FaceKit, OpenRigLogic (.dna), glTF/MPFB2, and Smoke sources.
pub trait FaceSource {
    fn pose_scene(
        &mut self,
        rng: &mut dyn rand::RngCore,
        expr55: &[f32; BLENDSHAPE_COUNT],
        r_head_world: Mat3,
    ) -> PosedScene;
}

fn canon_bs_name(name: &str) -> String {
    let s: String = name
        .chars()
        .filter(|c| !matches!(c, '_' | '-' | ' '))
        .flat_map(|c| c.to_lowercase())
        .collect();
    if let Some(prefix) = s.strip_suffix("left") {
        format!("{prefix}l")
    } else if let Some(prefix) = s.strip_suffix("right") {
        format!("{prefix}r")
    } else {
        s
    }
}

fn random_skin_material(rng: &mut dyn rand::RngCore, albedo_tex_id: Option<usize>) -> MaterialParams {
    let base_color = if albedo_tex_id.is_some() {
        let s: f32 = rng.gen_range(0.88..1.05);
        [s, s * rng.gen_range(0.96..1.02), s * rng.gen_range(0.94..1.02)]
    } else {
        let tone: f32 = rng.gen_range(0.0..1.0);
        [0.30 + 0.48 * tone, 0.20 + 0.36 * tone, 0.14 + 0.28 * tone]
    };
    MaterialParams {
        base_color,
        roughness: rng.gen_range(0.38..0.58),
        sss_wrap: rng.gen_range(0.22..0.38),
        albedo_tex_id,
        is_cavity: false,
    }
}

// ---------------------------------------------------------------------------
// 1) ICT-FaceKit Source
// ---------------------------------------------------------------------------

pub struct IctSource {
    model: FaceModel,
    tri_indices: Vec<u32>,
    uv_per_vert: Vec<[f32; 2]>,
    expr55_map: [Vec<usize>; BLENDSHAPE_COUNT],
    center: Vec3,
    scale: f32,
    pos_buf: Vec<[f32; 3]>,
    nrm_buf: Vec<[f32; 3]>,
    skin_tex_id: Option<usize>,
}

impl IctSource {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let model = if p.extension().and_then(|e| e.to_str()) == Some("ictbin") {
            FaceModel::from_cache(p).map_err(|e| e.to_string())?
        } else {
            FaceModel::from_dir(p).map_err(|e| e.to_string())?
        };

        // Estimate head centroid and normalize to ~0.22m head height (Y-up facing +Z)
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for &v in &model.neutral_positions {
            let p3 = Vec3::from_array(v);
            min_p = min_p.min(p3);
            max_p = max_p.max(p3);
        }
        let center = 0.5 * (min_p + max_p);
        let height = (max_p.y - min_p.y).max(1e-4);
        let scale = 0.24 / height;

        let mut uv_per_vert = vec![[0.5, 0.5]; model.vertex_count()];
        for face in &model.faces {
            for c in face {
                if let Some(ui) = c.uv {
                    if let Some(&uv) = model.uvs.get(ui as usize) {
                        uv_per_vert[c.position as usize] = uv;
                    }
                }
            }
        }

        let mut by_canon: HashMap<String, usize> = HashMap::new();
        for (i, t) in model.expression_targets.iter().enumerate() {
            by_canon.insert(canon_bs_name(&t.name), i);
        }
        let mut expr55_map: [Vec<usize>; BLENDSHAPE_COUNT] = std::array::from_fn(|_| Vec::new());
        for (i, &name) in BLENDSHAPE_55_NAMES.iter().enumerate() {
            let cn = canon_bs_name(name);
            if let Some(&idx) = by_canon.get(&cn) {
                expr55_map[i].push(idx);
            } else if let (Some(&il), Some(&ir)) = (
                by_canon.get(&format!("{cn}l")),
                by_canon.get(&format!("{cn}r")),
            ) {
                expr55_map[i].push(il);
                expr55_map[i].push(ir);
            }
        }

        let tri_indices = model.triangulated_indices();
        let n = model.vertex_count();
        Ok(Self {
            model,
            tri_indices,
            uv_per_vert,
            expr55_map,
            center,
            scale,
            pos_buf: vec![[0.0; 3]; n],
            nrm_buf: vec![[0.0; 3]; n],
            skin_tex_id: None,
        })
    }

    pub fn set_skin_texture(&mut self, tex_id: Option<usize>) {
        self.skin_tex_id = tex_id;
    }
}

impl FaceSource for IctSource {
    fn pose_scene(
        &mut self,
        rng: &mut dyn rand::RngCore,
        expr55: &[f32; BLENDSHAPE_COUNT],
        r_head_world: Mat3,
    ) -> PosedScene {
        let mut id_w = vec![0.0f32; self.model.identity_count()];
        for w in &mut id_w {
            *w = rng.gen_range(-1.2..1.2);
        }
        let mut exp_w = vec![0.0f32; self.model.expression_count()];
        for (i, targets) in self.expr55_map.iter().enumerate() {
            for &ti in targets {
                exp_w[ti] = exp_w[ti].max(expr55[i]);
            }
        }

        self.model.deform_into(&id_w, &exp_w, &mut self.pos_buf);
        self.model
            .compute_vertex_normals_into(&self.pos_buf, &mut self.nrm_buf);

        let mut vertices = Vec::with_capacity(self.pos_buf.len());
        let mut head_world_verts = Vec::with_capacity(self.pos_buf.len());
        for i in 0..self.pos_buf.len() {
            let local = (Vec3::from_array(self.pos_buf[i]) - self.center) * self.scale;
            let wp = r_head_world * local;
            let wn = (r_head_world * Vec3::from_array(self.nrm_buf[i])).normalize_or_zero();
            head_world_verts.push(wp);
            vertices.push(Vertex {
                position: wp.to_array(),
                normal: wn.to_array(),
                uv: self.uv_per_vert[i],
            });
        }

        let skin_mat = random_skin_material(rng, self.skin_tex_id);
        let skin_color = skin_mat.base_color;
        PosedScene {
            draw_calls: vec![DrawCall {
                vertices,
                indices: self.tri_indices.clone(),
                material: skin_mat,
            }],
            head_world_verts,
            skin_color,
            has_bs: true,
            // ICT-FaceKit is a single head shell without separate textured eyeballs.
            has_gaze: false,
        }
    }
}

// ---------------------------------------------------------------------------
// 2) OpenRigLogic (.dna) Source
// ---------------------------------------------------------------------------

struct DnaMeshCache {
    name: String,
    neutral: Vec<Vec3>,
    uv_per_vert: Vec<[f32; 2]>,
    tri_indices: Vec<u32>,
    bs_targets: Vec<(u16, Vec<u32>, Vec<Vec3>)>,
    skin_joints: Vec<Vec<u16>>,
    skin_weights: Vec<Vec<f32>>,
}

pub struct RigLogicSource {
    _rl: RigLogic,
    inst: RigInstance,
    mapper: Arkit55RigMapper,
    skeleton: DnaSkeleton,
    meshes: Vec<DnaMeshCache>,
    head_mesh_idx: usize,
    has_eye_mesh: bool,
    pivot: Vec3,
    unit_scale: f32,
    skin_tex_id: Option<usize>,
    eye_tex_ids: Vec<usize>,
}

impl RigLogicSource {
    pub fn load(dna_path: impl AsRef<Path>) -> Result<Self, String> {
        let dna = DnaReader::from_file(dna_path, DataLayer::All).map_err(|e| e.to_string())?;
        let rl = RigLogic::new(&dna, &Configuration::default()).map_err(|e| e.to_string())?;
        let inst = rl.create_instance().map_err(|e| e.to_string())?;
        let mapper = Arkit55RigMapper::from_dna(&dna);
        let skeleton = DnaSkeleton::from_dna(&dna);
        let unit_scale = dna.translation_unit().to_meters_scale();

        let lod0_meshes = dna.mesh_indices_for_lod(0);
        let active: Vec<u16> = if lod0_meshes.is_empty() {
            (0..dna.mesh_count()).collect()
        } else {
            lod0_meshes.to_vec()
        };

        let mut meshes = Vec::new();
        let mut head_mesh_idx = 0usize;

        for mi in active {
            let name = dna.mesh_name(mi).to_string();
            let lname = name.to_ascii_lowercase();
            if ["saliva", "cartilage", "eyeedge", "eyeshell"]
                .iter()
                .any(|s| lname.contains(s))
            {
                continue;
            }
            let xs = dna.vertex_position_xs(mi);
            let ys = dna.vertex_position_ys(mi);
            let zs = dna.vertex_position_zs(mi);
            let v_count = xs.len();
            let mut neutral = Vec::with_capacity(v_count);
            for i in 0..v_count {
                neutral.push(Vec3::new(xs[i], ys[i], zs[i]));
            }

            let layout_pos = dna.vertex_layout_position_indices(mi);
            let layout_uv = dna.vertex_layout_uv_indices(mi);
            let us = dna.vertex_uv_us(mi);
            let vs = dna.vertex_uv_vs(mi);
            let mut uv_per_vert = vec![[0.5, 0.5]; v_count];
            for li in 0..layout_pos.len().min(layout_uv.len()) {
                let pi = layout_pos[li] as usize;
                let ui = layout_uv[li] as usize;
                if pi < v_count && ui < us.len() && ui < vs.len() {
                    uv_per_vert[pi] = [us[ui], vs[ui]];
                }
            }

            let mut tri_indices = Vec::new();
            for f in 0..dna.face_count(mi) {
                let fl = dna.face_vertex_layout_indices(mi, f);
                if fl.len() >= 3 {
                    let i0 = layout_pos[fl[0] as usize];
                    for k in 1..(fl.len() - 1) {
                        tri_indices.push(i0);
                        tri_indices.push(layout_pos[fl[k] as usize]);
                        tri_indices.push(layout_pos[fl[k + 1] as usize]);
                    }
                }
            }

            let mut bs_targets = Vec::new();
            for ti in 0..dna.blendshape_target_count(mi) {
                let ch = dna.blendshape_channel_index(mi, ti);
                let vids = dna.blendshape_target_vertex_indices(mi, ti).to_vec();
                let dxs = dna.blendshape_target_delta_xs(mi, ti);
                let dys = dna.blendshape_target_delta_ys(mi, ti);
                let dzs = dna.blendshape_target_delta_zs(mi, ti);
                let mut deltas = Vec::with_capacity(vids.len());
                for k in 0..vids.len() {
                    deltas.push(Vec3::new(dxs[k], dys[k], dzs[k]));
                }
                bs_targets.push((ch, vids, deltas));
            }

            let sw_count = dna.skin_weights_count(mi) as usize;
            let mut skin_joints = Vec::with_capacity(v_count);
            let mut skin_weights = Vec::with_capacity(v_count);
            for v in 0..v_count {
                if v < sw_count {
                    skin_joints.push(dna.skin_weights_joint_indices(mi, v as u32).to_vec());
                    skin_weights.push(dna.skin_weights_values(mi, v as u32).to_vec());
                } else {
                    skin_joints.push(Vec::new());
                    skin_weights.push(Vec::new());
                }
            }

            if lname.contains("head") {
                head_mesh_idx = meshes.len();
            }
            meshes.push(DnaMeshCache {
                name,
                neutral,
                uv_per_vert,
                tri_indices,
                bs_targets,
                skin_joints,
                skin_weights,
            });
        }

        if meshes.is_empty() {
            return Err("No renderable meshes found in DNA".into());
        }

        let head = &meshes[head_mesh_idx];
        let pivot = head.neutral.iter().copied().sum::<Vec3>() / (head.neutral.len().max(1) as f32);
        let has_eye_mesh = meshes.iter().any(|m| {
            let l = m.name.to_ascii_lowercase();
            l.contains("eye") && !l.contains("lash")
        });

        Ok(Self {
            _rl: rl,
            inst,
            mapper,
            skeleton,
            meshes,
            head_mesh_idx,
            has_eye_mesh,
            pivot,
            unit_scale,
            skin_tex_id: None,
            eye_tex_ids: Vec::new(),
        })
    }

    pub fn set_textures(&mut self, skin_tex_id: Option<usize>, eye_tex_ids: Vec<usize>) {
        self.skin_tex_id = skin_tex_id;
        self.eye_tex_ids = eye_tex_ids;
    }
}

fn compute_smooth_normals(positions: &[Vec3], tri_indices: &[u32]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in tri_indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let e1 = positions[i1] - positions[i0];
        let e2 = positions[i2] - positions[i0];
        let n = e1.cross(e2);
        normals[i0] += n;
        normals[i1] += n;
        normals[i2] += n;
    }
    for n in &mut normals {
        *n = n.normalize_or_zero();
        if n.length_squared() < 1e-6 {
            *n = Vec3::Z;
        }
    }
    normals
}

impl FaceSource for RigLogicSource {
    fn pose_scene(
        &mut self,
        rng: &mut dyn rand::RngCore,
        expr55: &[f32; BLENDSHAPE_COUNT],
        r_head_world: Mat3,
    ) -> PosedScene {
        self.mapper.apply(&mut self.inst, expr55);
        self.inst.calculate();

        let joint_out = self.inst.joint_outputs().to_vec();
        let bs_out = self.inst.blendshape_outputs().to_vec();
        let skin_mats = self.skeleton.compute_skin_matrices(&joint_out);
        let skin_mat = random_skin_material(rng, self.skin_tex_id);
        let skin_color = skin_mat.base_color;
        let eye_tex_id = if self.eye_tex_ids.is_empty() {
            None
        } else {
            Some(self.eye_tex_ids[rng.gen_range(0..self.eye_tex_ids.len())])
        };

        let mut draw_calls = Vec::with_capacity(self.meshes.len());
        let mut head_world_verts = Vec::new();

        for (m_i, mc) in self.meshes.iter().enumerate() {
            let mut posed = mc.neutral.clone();
            for (ch, vids, deltas) in &mc.bs_targets {
                let w = bs_out.get(*ch as usize).copied().unwrap_or(0.0);
                if w.abs() > 1e-6 {
                    for (&vi, &d) in vids.iter().zip(deltas.iter()) {
                        posed[vi as usize] += d * w;
                    }
                }
            }

            // LBS skinning + normalize around pivot in meters
            let mut world_pts = Vec::with_capacity(posed.len());
            for (v, &p) in posed.iter().enumerate() {
                let mut skinned = Vec3::ZERO;
                let mut w_sum = 0.0f32;
                if !skin_mats.is_empty() {
                    for (&ji, &w) in mc.skin_joints[v].iter().zip(mc.skin_weights[v].iter()) {
                        if let Some(m) = skin_mats.get(ji as usize) {
                            skinned += m.transform_point3(p) * w;
                            w_sum += w;
                        }
                    }
                }
                if w_sum < 1.0 - 1e-5 {
                    skinned += p * (1.0 - w_sum).clamp(0.0, 1.0);
                }
                let local_m = (skinned - self.pivot) * self.unit_scale;
                world_pts.push(r_head_world * local_m);
            }

            let normals = compute_smooth_normals(&world_pts, &mc.tri_indices);
            let vertices: Vec<Vertex> = world_pts
                .iter()
                .zip(normals.iter())
                .zip(mc.uv_per_vert.iter())
                .map(|((&p, &n), &uv)| Vertex {
                    position: p.to_array(),
                    normal: n.to_array(),
                    uv,
                })
                .collect();

            let lname = mc.name.to_ascii_lowercase();
            let material = if lname.contains("eye") && !lname.contains("lash") {
                MaterialParams {
                    base_color: if eye_tex_id.is_some() {
                        [1.0, 1.0, 1.0]
                    } else {
                        [0.88, 0.86, 0.84]
                    },
                    roughness: 0.08,
                    sss_wrap: 0.0,
                    albedo_tex_id: eye_tex_id,
                    is_cavity: false,
                }
            } else if lname.contains("teeth")
                || lname.contains("mouth")
                || lname.contains("tongue")
                || lname.contains("gum")
            {
                MaterialParams {
                    base_color: [0.86, 0.83, 0.76],
                    roughness: 0.22,
                    sss_wrap: 0.0,
                    albedo_tex_id: None,
                    is_cavity: true,
                }
            } else {
                skin_mat.clone()
            };

            if m_i == self.head_mesh_idx {
                head_world_verts = world_pts;
            }
            draw_calls.push(DrawCall {
                vertices,
                indices: mc.tri_indices.clone(),
                material,
            });
        }

        PosedScene {
            draw_calls,
            head_world_verts,
            skin_color,
            has_bs: true,
            // Only emit gaze supervision when textured eyeballs (with iris/pupil) are rendered.
            has_gaze: self.has_eye_mesh && eye_tex_id.is_some(),
        }
    }
}

// ---------------------------------------------------------------------------
// 3) glTF / GLB Source (for pre-exported MPFB2 characters)
// ---------------------------------------------------------------------------

pub struct GlbSource {
    local_positions: Vec<Vec3>,
    local_normals: Vec<Vec3>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl GlbSource {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let (doc, buffers, _) = gltf::import(path.as_ref()).map_err(|e| e.to_string())?;
        let mut all_pos = Vec::new();
        let mut all_nrm = Vec::new();
        let mut all_uv = Vec::new();
        let mut all_idx = Vec::new();

        for mesh in doc.meshes() {
            for prim in mesh.primitives() {
                let reader = prim.reader(|b| Some(&buffers[b.index()].0));
                let Some(positions) = reader.read_positions() else {
                    continue;
                };
                let base = all_pos.len() as u32;
                let pos_vec: Vec<Vec3> = positions.map(Vec3::from_array).collect();
                let nrm_vec: Vec<Vec3> = reader
                    .read_normals()
                    .map(|it| it.map(Vec3::from_array).collect())
                    .unwrap_or_else(|| vec![Vec3::Z; pos_vec.len()]);
                let uv_vec: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|tc| tc.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.5, 0.5]; pos_vec.len()]);
                let idx_vec: Vec<u32> = reader
                    .read_indices()
                    .map(|it| it.into_u32().map(|i| i + base).collect())
                    .unwrap_or_else(|| (0..pos_vec.len() as u32).map(|i| i + base).collect());

                all_pos.extend(pos_vec);
                all_nrm.extend(nrm_vec);
                all_uv.extend(uv_vec);
                all_idx.extend(idx_vec);
            }
        }
        if all_pos.is_empty() {
            return Err("No mesh primitives found in glTF/GLB".into());
        }

        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for &p in &all_pos {
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
        let center = 0.5 * (min_p + max_p);
        let height = (max_p.y - min_p.y).max(1e-4);
        let scale = 0.24 / height;
        for p in &mut all_pos {
            *p = (*p - center) * scale;
        }

        Ok(Self {
            local_positions: all_pos,
            local_normals: all_nrm,
            uvs: all_uv,
            indices: all_idx,
        })
    }
}

impl FaceSource for GlbSource {
    fn pose_scene(
        &mut self,
        rng: &mut dyn rand::RngCore,
        _expr55: &[f32; BLENDSHAPE_COUNT],
        r_head_world: Mat3,
    ) -> PosedScene {
        let mut vertices = Vec::with_capacity(self.local_positions.len());
        let mut head_world_verts = Vec::with_capacity(self.local_positions.len());
        for i in 0..self.local_positions.len() {
            let wp = r_head_world * self.local_positions[i];
            let wn = (r_head_world * self.local_normals[i]).normalize_or_zero();
            head_world_verts.push(wp);
            vertices.push(Vertex {
                position: wp.to_array(),
                normal: wn.to_array(),
                uv: self.uvs[i],
            });
        }
        let skin_mat = random_skin_material(rng, None);
        let skin_color = skin_mat.base_color;
        PosedScene {
            draw_calls: vec![DrawCall {
                vertices,
                indices: self.indices.clone(),
                material: skin_mat,
            }],
            head_world_verts,
            skin_color,
            has_bs: false,
            has_gaze: false,
        }
    }
}

// ---------------------------------------------------------------------------
// 4) Procedural Smoke Sphere Source (for CI / zero-asset GPU pipeline self-test)
// ---------------------------------------------------------------------------

pub struct SmokeSource {
    local_positions: Vec<Vec3>,
    local_normals: Vec<Vec3>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl SmokeSource {
    pub fn new() -> Self {
        let stacks = 24u32;
        let slices = 32u32;
        let radius = 0.11f32;
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut uvs = Vec::new();
        let mut idx = Vec::new();

        for i in 0..=stacks {
            let v = i as f32 / stacks as f32;
            let phi = v * std::f32::consts::PI;
            for j in 0..=slices {
                let u = j as f32 / slices as f32;
                let theta = u * 2.0 * std::f32::consts::PI;
                let n = Vec3::new(
                    phi.sin() * theta.cos(),
                    phi.cos(),
                    phi.sin() * theta.sin(),
                );
                pos.push(n * radius);
                nrm.push(n);
                uvs.push([u, v]);
            }
        }
        let stride = slices + 1;
        for i in 0..stacks {
            for j in 0..slices {
                let a = i * stride + j;
                let b = a + 1;
                let c = (i + 1) * stride + j;
                let d = c + 1;
                idx.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        Self {
            local_positions: pos,
            local_normals: nrm,
            uvs,
            indices: idx,
        }
    }
}

impl Default for SmokeSource {
    fn default() -> Self {
        Self::new()
    }
}

impl FaceSource for SmokeSource {
    fn pose_scene(
        &mut self,
        rng: &mut dyn rand::RngCore,
        _expr55: &[f32; BLENDSHAPE_COUNT],
        r_head_world: Mat3,
    ) -> PosedScene {
        let mut vertices = Vec::with_capacity(self.local_positions.len());
        let mut head_world_verts = Vec::with_capacity(self.local_positions.len());
        for i in 0..self.local_positions.len() {
            let wp = r_head_world * self.local_positions[i];
            let wn = (r_head_world * self.local_normals[i]).normalize_or_zero();
            head_world_verts.push(wp);
            vertices.push(Vertex {
                position: wp.to_array(),
                normal: wn.to_array(),
                uv: self.uvs[i],
            });
        }
        let skin_mat = random_skin_material(rng, None);
        let skin_color = skin_mat.base_color;
        PosedScene {
            draw_calls: vec![DrawCall {
                vertices,
                indices: self.indices.clone(),
                material: skin_mat,
            }],
            head_world_verts,
            skin_color,
            has_bs: true,
            has_gaze: false,
        }
    }
}
