//! Track export / import (`--export-tracks`, `--tracks`): lets a human review the automatic
//! result (delete a false track, extend or add one with keyframes) and re-render without
//! running detection again. The file holds only boxes — never pixels.
use anyhow::{bail, Context, Result};
use buram_core::PlanTrack;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Serialize, Deserialize)]
pub struct TrackFile {
    pub version: u32,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub frames: u32,
    pub tracks: Vec<TrackJson>,
}

#[derive(Serialize, Deserialize)]
pub struct TrackJson {
    pub id: u32,
    /// Set to `false` to drop this track (false positive) without deleting it.
    #[serde(default = "yes")]
    pub enabled: bool,
    /// `[frame, x, y, w, h]` keyframes; boxes between keys are linearly interpolated.
    pub keys: Vec<[f32; 5]>,
}

fn yes() -> bool {
    true
}

pub fn write(
    path: &Path,
    w: u32,
    h: u32,
    fps: f64,
    frames: usize,
    tracks: &[PlanTrack],
) -> Result<()> {
    let tf = TrackFile {
        version: 1,
        width: w,
        height: h,
        fps,
        frames: frames as u32,
        tracks: tracks
            .iter()
            .map(|t| TrackJson {
                id: t.id,
                enabled: true,
                keys: t
                    .to_keyframes(0.03)
                    .into_iter()
                    .map(|k| k.map(|v| (v * 10.0).round() / 10.0))
                    .collect(),
            })
            .collect(),
    };
    std::fs::write(path, serde_json::to_string_pretty(&tf)?)
        .with_context(|| format!("write {}", path.display()))
}

/// Read a track file. Returns the enabled tracks and the frame count it was made for.
pub fn read(path: &Path, w: u32, h: u32) -> Result<(Vec<PlanTrack>, u32)> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let tf: TrackFile = serde_json::from_str(&text).context("invalid tracks file")?;
    if tf.version != 1 {
        bail!("unsupported tracks file version {}", tf.version);
    }
    if tf.width != w || tf.height != h {
        bail!(
            "tracks were made for {}x{}, the video is {}x{}",
            tf.width,
            tf.height,
            w,
            h
        );
    }
    let tracks = tf
        .tracks
        .iter()
        .filter(|t| t.enabled)
        .map(|t| PlanTrack::from_keyframes(t.id, &t.keys))
        .collect();
    Ok((tracks, tf.frames))
}
