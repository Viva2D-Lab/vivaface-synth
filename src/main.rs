use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use glam::Vec3;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use vivaface_synth::occluders::{make_glasses_occluder, make_hand_occluder, make_mask_occluder};
use vivaface_synth::renderer::{CameraParams, HeadlessRenderer};
use vivaface_synth::sampler::{
    compute_canonical_rot_mat, sample_expression_55, sample_head_centric_gaze,
    sample_head_rotation, CAM_RIG,
};
use vivaface_synth::schema::{FrameLabel, TarShardWriter, LANDMARK_COUNT, V6_LANDMARK_COUNT};
use vivaface_synth::sources::{FaceSource, GlbSource, IctSource, RigLogicSource, SmokeSource};

#[derive(Parser)]
#[command(name = "vivaface-synth", about = "Headless wgpu synthetic face dataset generator for VivaFace")]
struct Cli {
    #[command(subcommand)]
    source: SourceCmd,

    /// Output directory for .tar shards
    #[arg(long, default_value = "./shards", global = true)]
    out_dir: PathBuf,

    /// Optional directory containing .hdr/.png/.jpg equirectangular environment maps
    #[arg(long, global = true)]
    hdri_dir: Option<PathBuf>,

    /// Optional directory containing albedo textures (*skin*/*head*/*face* and *eye*/*iris*)
    #[arg(long, global = true)]
    textures_dir: Option<PathBuf>,

    /// Disable procedural 3D occluders (glasses, mask, hand)
    #[arg(long, default_value_t = false, global = true)]
    no_occluders: bool,

    /// Optional JSON file of 108 vertex indices on the head mesh
    #[arg(long, global = true)]
    vid_file: Option<PathBuf>,

    /// Optional JSON file of 192 v0.6 vertex indices on the head mesh
    #[arg(long, global = true)]
    vid_file_192: Option<PathBuf>,

    /// Number of random poses to render (each pose renders 5 camera views)
    #[arg(long, default_value_t = 100, global = true)]
    poses: usize,

    /// Frames per .tar shard
    #[arg(long, default_value_t = 10000, global = true)]
    shard_size: usize,

    /// Square render resolution in pixels
    #[arg(long, default_value_t = 256, global = true)]
    size: u32,

    /// JPEG quality (50-100)
    #[arg(long, default_value_t = 92, global = true)]
    jpeg_quality: u8,

    /// Render extreme |yaw| > 85 deg negative samples (presence = 0)
    #[arg(long, default_value_t = false, global = true)]
    neg_extreme: bool,

    /// RNG seed
    #[arg(long, default_value_t = 42, global = true)]
    seed: u64,
}

#[derive(Subcommand)]
enum SourceCmd {
    /// Render from USC ICT-FaceKit directory or .ictbin binary cache
    Ict {
        #[arg(long)]
        path: PathBuf,
    },
    /// Render from MetaHuman OpenRigLogic .dna file
    Riglogic {
        #[arg(long)]
        dna: PathBuf,
    },
    /// Render from pre-exported MPFB2 / glTF .glb file
    Glb {
        #[arg(long)]
        path: PathBuf,
    },
    /// Render procedural smoke-test sphere (verifies wgpu + tar pipeline without external assets)
    Smoke,
}

fn load_vids(path: Option<&Path>, expected: usize) -> Result<Option<Vec<usize>>, String> {
    let Some(p) = path else { return Ok(None) };
    let text = fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?;
    let val: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", p.display()))?;
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{} must be a JSON array", p.display()))?;
    let mut out = Vec::with_capacity(expected);
    for item in arr.iter().take(expected) {
        let vid = if let Some(u) = item.as_u64() {
            u as usize
        } else if let Some(u) = item.get("vid").and_then(|v| v.as_u64()) {
            u as usize
        } else {
            return Err(format!("invalid entry in {}", p.display()));
        };
        out.push(vid);
    }
    if out.len() != expected {
        return Err(format!(
            "expected {expected} vertex indices in {}, got {}",
            p.display(),
            out.len()
        ));
    }
    Ok(Some(out))
}

fn collect_hdris(dir: Option<&Path>) -> Vec<PathBuf> {
    let Some(d) = dir else { return Vec::new() };
    let mut files = Vec::new();
    if let Ok(entries) = fs::read_dir(d) {
        for e in entries.flatten() {
            let p = e.path();
            if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                if matches!(ext.to_ascii_lowercase().as_str(), "hdr" | "png" | "jpg" | "jpeg") {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    files
}

fn find_texture_in_dir(dir: &Path, keywords: &[&str]) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut matches = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        if !matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "tga" | "webp") {
            continue;
        }
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if keywords.iter().any(|k| name.contains(k)) {
            matches.push(p);
        }
    }
    matches.sort();
    matches.into_iter().next()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let mut rng = StdRng::seed_from_u64(cli.seed);

    let mut renderer = HeadlessRenderer::new(cli.size, cli.size)?;

    let skin_tex_id = cli
        .textures_dir
        .as_deref()
        .and_then(|d| find_texture_in_dir(d, &["skin", "head", "face", "albedo", "diffuse"]))
        .and_then(|p| renderer.upload_texture_from_file(&p).ok());

    let eye_tex_id_file = cli
        .textures_dir
        .as_deref()
        .and_then(|d| find_texture_in_dir(d, &["eye", "iris"]))
        .and_then(|p| renderer.upload_texture_from_file(&p).ok());

    let (mut source, base_prefix): (Box<dyn FaceSource>, &str) = match &cli.source {
        SourceCmd::Ict { path } => {
            let mut src = IctSource::load(path)?;
            src.set_skin_texture(skin_tex_id);
            (Box::new(src), "ict_hdri")
        }
        SourceCmd::Riglogic { dna } => {
            let mut src = RigLogicSource::load(dna)?;
            let eye_tex_ids = if let Some(id) = eye_tex_id_file {
                vec![id]
            } else {
                // Procedural iris/pupil textures across realistic eye colors
                let iris_palette: [[u8; 3]; 5] = [
                    [62, 42, 28],   // dark brown
                    [112, 74, 42],  // warm brown
                    [104, 110, 62], // hazel
                    [72, 118, 158], // blue
                    [74, 124, 92],  // green
                ];
                iris_palette
                    .into_iter()
                    .map(|rgb| renderer.create_procedural_eye_texture(rgb))
                    .collect()
            };
            src.set_textures(skin_tex_id, eye_tex_ids);
            (Box::new(src), "mh_rl")
        }
        SourceCmd::Glb { path } => (Box::new(GlbSource::load(path)?), "mpfb2"),
        SourceCmd::Smoke => (Box::new(SmokeSource::new()), "smoke"),
    };

    let prefix = if cli.neg_extreme {
        format!("{base_prefix}_neg")
    } else {
        base_prefix.to_string()
    };

    let vids_108 = load_vids(cli.vid_file.as_deref(), LANDMARK_COUNT)?;
    let vids_192 = load_vids(cli.vid_file_192.as_deref(), V6_LANDMARK_COUNT)?;
    let hdris = collect_hdris(cli.hdri_dir.as_deref());

    let mut writer = TarShardWriter::new(&cli.out_dir, &prefix, cli.shard_size, cli.jpeg_quality)?;

    let t0 = Instant::now();
    for p_idx in 0..cli.poses {
        if !hdris.is_empty() && p_idx % 4 == 0 {
            let h = &hdris[rng.gen_range(0..hdris.len())];
            let _ = renderer.set_hdri_from_file(h);
        }

        let gaze = sample_head_centric_gaze(&mut rng);
        let expr55 = sample_expression_55(&mut rng, gaze);
        let r_head_world = sample_head_rotation(&mut rng, cli.neg_extreme);
        let mut scene = source.pose_scene(&mut rng, &expr55, r_head_world);

        if !cli.neg_extreme && !cli.no_occluders {
            if rng.gen_bool(0.30) {
                scene
                    .draw_calls
                    .extend(make_glasses_occluder(&mut rng, r_head_world));
            }
            if rng.gen_bool(0.10) {
                scene
                    .draw_calls
                    .push(make_mask_occluder(&mut rng, r_head_world));
            }
            if rng.gen_bool(0.12) {
                scene
                    .draw_calls
                    .push(make_hand_occluder(&mut rng, r_head_world, scene.skin_color));
            }
        }

        let light_az = rng.gen_range(-1.3..1.3f32);
        let light_el = rng.gen_range(-0.2..0.9f32);
        let light_dir = Vec3::new(
            light_el.cos() * light_az.sin(),
            light_el.sin(),
            light_el.cos() * light_az.cos(),
        )
        .normalize();
        let light_intensity = rng.gen_range(0.75..1.45);
        let light_color = [
            light_intensity * rng.gen_range(0.90..1.05),
            light_intensity * rng.gen_range(0.92..1.02),
            light_intensity * rng.gen_range(0.85..1.05),
        ];
        let hdri_yaw = rng.gen_range(0.0..std::f32::consts::TAU);
        let hdri_exposure = rng.gen_range(0.55..1.45);

        for (cam_name, azim_deg, elev_deg, dist) in CAM_RIG {
            let az = (azim_deg + rng.gen_range(-5.0..5.0)).to_radians();
            let el = (elev_deg + rng.gen_range(-5.0..5.0)).to_radians();
            // Cover both standard portrait lenses (34-50 deg) and close-up desktop webcams (55-72 deg)
            let (fov_deg, eff_dist) = if rng.gen_bool(0.35) {
                (rng.gen_range(55.0..72.0f32), dist * 0.65)
            } else {
                (rng.gen_range(34.0..50.0f32), dist)
            };
            let cam_pos = Vec3::new(
                eff_dist * el.cos() * az.sin(),
                eff_dist * el.sin(),
                eff_dist * el.cos() * az.cos(),
            );
            let cam = CameraParams {
                position: cam_pos,
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y_rad: fov_deg.to_radians(),
                near: 0.05,
                far: 5.0,
                light_dir,
                light_color,
                ambient_color: [0.35, 0.35, 0.38],
                hdri_yaw,
                hdri_exposure,
            };

            let frame = renderer.render(&cam, &scene.draw_calls);
            let rot_mat = compute_canonical_rot_mat(r_head_world, frame.view);

            let (lm_xy, lm_z, lm_vis) = if let Some(ref vids) = vids_108 {
                let mut xy = Vec::with_capacity(vids.len());
                let mut zs = Vec::with_capacity(vids.len());
                let mut vis = Vec::with_capacity(vids.len());
                for &vi in vids {
                    let wp = scene
                        .head_world_verts
                        .get(vi)
                        .copied()
                        .unwrap_or(Vec3::ZERO);
                    let (p2, z, v) = frame.project_landmark(wp, 0.004);
                    xy.push(p2);
                    zs.push(z);
                    vis.push(v);
                }
                (Some(xy), Some(zs), Some(vis))
            } else {
                (None, None, None)
            };

            let vis_98 = lm_vis
                .as_ref()
                .map(|v| v.iter().take(98).filter(|&&x| x > 0.5).count())
                .unwrap_or(98);

            let label = if cli.neg_extreme || (vids_108.is_some() && vis_98 < 35) {
                FrameLabel::negative()
            } else {
                let (lm192_xy, lm192_z, lm192_vis) = if let Some(ref vids) = vids_192 {
                    let mut xy = Vec::with_capacity(vids.len());
                    let mut zs = Vec::with_capacity(vids.len());
                    let mut vis = Vec::with_capacity(vids.len());
                    for &vi in vids {
                        let wp = scene
                            .head_world_verts
                            .get(vi)
                            .copied()
                            .unwrap_or(Vec3::ZERO);
                        let (p2, z, v) = frame.project_landmark(wp, 0.004);
                        xy.push(p2);
                        zs.push(z);
                        vis.push(v);
                    }
                    (Some(xy), Some(zs), Some(vis))
                } else {
                    (None, None, None)
                };

                let has_lm = if vids_108.is_some() { 1.0 } else { 0.0 };
                FrameLabel {
                    rot_mat: Some(rot_mat),
                    rot_aligned: Some(true),
                    lm_aligned: Some(vids_108.is_some()),
                    presence: 1.0,
                    blendshapes: scene.has_bs.then(|| expr55.to_vec()),
                    gaze: scene.has_gaze.then_some(gaze),
                    lm_xy,
                    lm_z,
                    lm_vis,
                    lm192_xy,
                    lm192_z,
                    lm192_vis,
                    has_pose: 1.0,
                    has_bs: if scene.has_bs { 1.0 } else { 0.0 },
                    has_gaze_head: if scene.has_gaze { 1.0 } else { 0.0 },
                    has_gaze_cam: 0.0,
                    has_lm_xy: has_lm,
                    has_lm_z: has_lm,
                    has_lm_vis: has_lm,
                    is_real: 0.0,
                }
            };

            let key = format!("{prefix}_p{p_idx:06}_{cam_name}");
            writer.add_frame(&key, &frame.rgb, &label)?;
        }

        if (p_idx + 1) % 20 == 0 || p_idx + 1 == cli.poses {
            let dt = t0.elapsed().as_secs_f64();
            let frames = writer.total_frames();
            println!(
                "[vivaface-synth] pose {}/{} | frames={} | {:.1}s ({:.1} fps)",
                p_idx + 1,
                cli.poses,
                frames,
                dt,
                frames as f64 / dt.max(1e-3)
            );
        }
    }

    let total = writer.total_frames();
    writer.finish()?;
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[vivaface-synth] done: {} frames in {:.2}s ({:.1} fps) -> {}",
        total,
        dt,
        total as f64 / dt.max(1e-3),
        cli.out_dir.display()
    );
    Ok(())
}
