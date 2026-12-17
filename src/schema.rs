use std::fs::{self, File};
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::{codecs::jpeg::JpegEncoder, DynamicImage, RgbImage};
use serde::Serialize;
use tar::{Builder, Header};

pub const BLENDSHAPE_COUNT: usize = 55;
pub const LANDMARK_COUNT: usize = 108;
pub const V6_LANDMARK_COUNT: usize = 192;

pub const BLENDSHAPE_55_NAMES: [&str; BLENDSHAPE_COUNT] = [
    "BrowDownLeft",
    "BrowDownRight",
    "BrowInnerUp",
    "BrowOuterUpLeft",
    "BrowOuterUpRight",
    "CheekPuff",
    "CheekSquintLeft",
    "CheekSquintRight",
    "EyeBlinkLeft",
    "EyeBlinkRight",
    "EyeLookDownLeft",
    "EyeLookDownRight",
    "EyeLookInLeft",
    "EyeLookInRight",
    "EyeLookOutLeft",
    "EyeLookOutRight",
    "EyeLookUpLeft",
    "EyeLookUpRight",
    "EyeSquintLeft",
    "EyeSquintRight",
    "EyeWideLeft",
    "EyeWideRight",
    "JawForward",
    "JawLeft",
    "JawOpen",
    "JawRight",
    "MouthClose",
    "MouthDimpleLeft",
    "MouthDimpleRight",
    "MouthFrownLeft",
    "MouthFrownRight",
    "MouthFunnel",
    "MouthLeft",
    "MouthLowerDownLeft",
    "MouthLowerDownRight",
    "MouthPressLeft",
    "MouthPressRight",
    "MouthPucker",
    "MouthRight",
    "MouthRollLower",
    "MouthRollUpper",
    "MouthShrugLower",
    "MouthShrugUpper",
    "MouthSmileLeft",
    "MouthSmileRight",
    "MouthStretchLeft",
    "MouthStretchRight",
    "MouthUpperUpLeft",
    "MouthUpperUpRight",
    "NoseSneerLeft",
    "NoseSneerRight",
    "TongueOut",
    "TongueUp",
    "TongueLeft",
    "TongueRight",
];

/// VivaFace TarShardDataset JSON label format.
#[derive(Debug, Clone, Serialize)]
pub struct FrameLabel {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rot_mat: Option<[[f32; 3]; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rot_aligned: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lm_aligned: Option<bool>,
    pub presence: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blendshapes: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gaze: Option<[f32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lm_xy: Option<Vec<[f32; 2]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lm_z: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lm_vis: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lm192_xy: Option<Vec<[f32; 2]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lm192_z: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lm192_vis: Option<Vec<f32>>,
    pub has_pose: f32,
    pub has_bs: f32,
    pub has_gaze_head: f32,
    pub has_gaze_cam: f32,
    pub has_lm_xy: f32,
    pub has_lm_z: f32,
    pub has_lm_vis: f32,
    pub is_real: f32,
}

impl FrameLabel {
    pub fn negative() -> Self {
        Self {
            rot_mat: None,
            rot_aligned: None,
            lm_aligned: None,
            presence: 0.0,
            blendshapes: None,
            gaze: None,
            lm_xy: None,
            lm_z: None,
            lm_vis: None,
            lm192_xy: None,
            lm192_z: None,
            lm192_vis: None,
            has_pose: 0.0,
            has_bs: 0.0,
            has_gaze_head: 0.0,
            has_gaze_cam: 0.0,
            has_lm_xy: 0.0,
            has_lm_z: 0.0,
            has_lm_vis: 0.0,
            is_real: 0.0,
        }
    }
}

/// Rolling `.tar` shard writer producing `<prefix>_00000.tar`, `<prefix>_00001.tar`, ...
pub struct TarShardWriter {
    out_dir: PathBuf,
    prefix: String,
    shard_size: usize,
    jpeg_quality: u8,
    shard_idx: usize,
    in_shard: usize,
    total_frames: usize,
    builder: Option<Builder<File>>,
}

impl TarShardWriter {
    pub fn new(
        out_dir: impl AsRef<Path>,
        prefix: impl Into<String>,
        shard_size: usize,
        jpeg_quality: u8,
    ) -> std::io::Result<Self> {
        let out_dir = out_dir.as_ref().to_path_buf();
        fs::create_dir_all(&out_dir)?;
        let mut s = Self {
            out_dir,
            prefix: prefix.into(),
            shard_size: shard_size.max(1),
            jpeg_quality: jpeg_quality.clamp(50, 100),
            shard_idx: 0,
            in_shard: 0,
            total_frames: 0,
            builder: None,
        };
        s.open_next_shard()?;
        Ok(s)
    }

    fn open_next_shard(&mut self) -> std::io::Result<()> {
        if let Some(mut b) = self.builder.take() {
            b.finish()?;
        }
        let path = self
            .out_dir
            .join(format!("{}_{:05}.tar", self.prefix, self.shard_idx));
        let file = File::create(path)?;
        self.builder = Some(Builder::new(file));
        self.in_shard = 0;
        Ok(())
    }

    pub fn add_frame(
        &mut self,
        key: &str,
        rgb: &RgbImage,
        label: &FrameLabel,
    ) -> std::io::Result<()> {
        if self.in_shard >= self.shard_size {
            self.shard_idx += 1;
            self.open_next_shard()?;
        }

        let mut jpg_buf = Vec::with_capacity(24 * 1024);
        {
            let mut enc = JpegEncoder::new_with_quality(&mut jpg_buf, self.jpeg_quality);
            enc.encode_image(&DynamicImage::ImageRgb8(rgb.clone()))
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        }
        let json_buf = serde_json::to_vec(label)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;

        let builder = self.builder.as_mut().unwrap();

        let mut jpg_hdr = Header::new_gnu();
        jpg_hdr.set_size(jpg_buf.len() as u64);
        jpg_hdr.set_mode(0o644);
        jpg_hdr.set_cksum();
        builder.append_data(&mut jpg_hdr, format!("{key}.jpg"), Cursor::new(&jpg_buf))?;

        let mut json_hdr = Header::new_gnu();
        json_hdr.set_size(json_buf.len() as u64);
        json_hdr.set_mode(0o644);
        json_hdr.set_cksum();
        builder.append_data(&mut json_hdr, format!("{key}.json"), Cursor::new(&json_buf))?;

        self.in_shard += 1;
        self.total_frames += 1;
        Ok(())
    }

    pub fn total_frames(&self) -> usize {
        self.total_frames
    }

    pub fn finish(mut self) -> std::io::Result<()> {
        if let Some(mut b) = self.builder.take() {
            b.finish()?;
        }
        Ok(())
    }
}

impl Drop for TarShardWriter {
    fn drop(&mut self) {
        if let Some(mut b) = self.builder.take() {
            let _ = b.finish();
        }
    }
}
