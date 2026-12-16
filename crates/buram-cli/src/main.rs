//! `buram` — detect faces in images and videos and censor them irreversibly.

mod det;
mod image_io;
mod tracks_io;
mod video;

use anyhow::{bail, Context, Result};
use buram_core::{Censor, CensorOptions, DetectParams, Mode, Shape};
use clap::Parser;
use std::path::{Path, PathBuf};

#[derive(Parser, Debug)]
#[command(
    name = "buram",
    version,
    about = "Detect faces in photos & videos and censor them in a way that cannot be reversed.",
    long_about = "Detect faces in photos & videos and censor them in a way that cannot be reversed.\n\n\
Secure modes (solid, noise, synthetic-blur, emoji) never use the original face pixels.\n\
Classic blur/pixelate are reversible (arXiv:2506.12344, 1609.00408) and need --allow-insecure.\n\
Output is re-encoded from raw pixels: EXIF/GPS/thumbnails/container metadata are NOT carried over."
)]
pub struct Args {
    /// Input image (png/jpg/webp/bmp/gif) or video (mp4/mov/mkv/webm/...; needs ffmpeg on PATH)
    input: PathBuf,
    /// Output file (default: <input>.buram.<ext>)
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Censor mode: solid | noise | synthetic-blur | emoji | pixelate (insecure) | blur (insecure)
    #[arg(short, long, default_value = "solid")]
    mode: String,
    /// Allow the reversible modes `pixelate` and `blur`
    #[arg(long)]
    allow_insecure: bool,
    /// Fill colour for `solid` (hex, e.g. 000000)
    #[arg(long, default_value = "000000")]
    color: String,
    /// Shape painted over faces: ellipse | rect
    #[arg(long, default_value = "ellipse")]
    shape: String,
    /// Extra size around each detection (0.5 = +50 %). Hair, ears and jaw identify people too.
    #[arg(long, default_value_t = 0.5)]
    pad: f32,
    /// Strength 0..1 (synthetic-blur coarseness, pixelate block / blur radius)
    #[arg(long, default_value_t = 0.6)]
    strength: f32,
    /// Smallest face to look for, in source pixels
    #[arg(long, default_value_t = 24.0)]
    min_face: f32,
    /// Face detector: `accurate` (default: multi-scale YuNet, model embedded, ~1 s/frame/core),
    /// `yunet` (single scale, faster, misses small/turned faces) or `pico` (fastest, weakest)
    #[arg(long, default_value = "accurate")]
    detector: String,
    /// Use this YuNet .onnx instead of the embedded one (--detector accurate|yunet)
    #[arg(long)]
    model: Option<PathBuf>,
    /// Detector cluster-score threshold. Lower = more sensitive (safer, more false positives)
    #[arg(long, default_value_t = 8.0)]
    min_score: f32,
    /// Detection runs on a copy whose longer side is at most this many px (0 = full size)
    #[arg(long)]
    detect_size: Option<u32>,
    /// Video: run the detector every N frames, the tracker interpolates in between
    /// (default 1 for `accurate`, 2 otherwise; higher is faster but leaks more)
    #[arg(long)]
    stride: Option<u32>,
    /// Video, accurate detector: run its most expensive scale only every N-th detection
    /// (default 2 = every other detection, ~1.6x faster than 1 with ~1.5 % less recall; 1 = every frame)
    #[arg(long)]
    hi_every: Option<u32>,
    /// Video: frames held before/after a face is seen (flash protection; default ~0.4 s)
    #[arg(long)]
    hold: Option<u32>,
    /// Video: encoder passed to ffmpeg (default: libx264, or libvpx-vp9 for .webm output)
    #[arg(long)]
    encoder: Option<String>,
    /// Video: constant rate factor (lower = better quality)
    #[arg(long, default_value_t = 20)]
    crf: u32,
    /// Detection threads (default: min(cores, 4); more is not faster and costs RAM)
    #[arg(short = 'j', long)]
    threads: Option<usize>,
    /// Video: write the detected face tracks (editable keyframes) to this JSON file
    #[arg(long)]
    export_tracks: Option<PathBuf>,
    /// Video: skip detection and censor using this (edited) tracks JSON. Set a track's
    /// "enabled" to false to drop it, or add/extend tracks with [frame,x,y,w,h] keyframes
    #[arg(long)]
    tracks: Option<PathBuf>,
    /// Print detections and exit without writing anything
    #[arg(long)]
    list: bool,
    /// Overwrite the output file if it exists
    #[arg(short = 'y', long)]
    force: bool,
    /// No progress bar
    #[arg(short, long)]
    quiet: bool,
}

pub struct Setup {
    pub detect: det::DetSpec,
    pub censor: CensorOptions,
    pub seed: [u8; 32],
}

impl Setup {
    pub fn censor(&self) -> Censor {
        Censor::new(self.seed)
    }
}

const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "gif"];

fn parse_color(s: &str) -> Result<[u8; 3]> {
    let s = s.trim_start_matches('#');
    if s.len() != 6 {
        bail!("colour must be 6 hex digits, got '{s}'");
    }
    let v = u32::from_str_radix(s, 16).context("colour must be hex")?;
    Ok([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

fn build_setup(a: &Args, is_video: bool) -> Result<Setup> {
    let mut mode = Mode::parse(&a.mode).with_context(|| {
        format!(
            "unknown mode '{}' (solid, noise, synthetic-blur, emoji, pixelate, blur)",
            a.mode
        )
    })?;
    if let Mode::Solid(_) = mode {
        mode = Mode::Solid(parse_color(&a.color)?);
    }
    if !mode.is_secure() {
        if !a.allow_insecure {
            bail!(
                "mode '{}' is REVERSIBLE: modern models can recover or re-identify faces from it \
(see docs/RESEARCH.md). Use a secure mode, or pass --allow-insecure if you accept that.",
                mode.name()
            );
        }
        eprintln!(
            "⚠  WARNING: '{}' is insecure; the original face can potentially be reconstructed.",
            mode.name()
        );
    }
    let shape = match a.shape.as_str() {
        "ellipse" => Shape::Ellipse,
        "rect" => Shape::Rect,
        o => bail!("unknown shape '{o}' (ellipse | rect)"),
    };
    let mut seed = [0u8; 32];
    getrandom::fill(&mut seed).map_err(|e| anyhow::anyhow!("no OS randomness: {e}"))?;
    let d = DetectParams::default();
    let (kind, model) = match a.detector.as_str() {
        "pico" => (det::Kind::Pico, None),
        "yunet" => (det::Kind::Yunet, Some(det::DetSpec::load_model(&a.model)?)),
        "accurate" => (
            det::Kind::Accurate,
            Some(det::DetSpec::load_model(&a.model)?),
        ),
        o => bail!("unknown detector '{o}' (accurate | yunet | pico)"),
    };
    // PICO threshold (cluster score ~4..12) mapped onto YuNet's 0..1 score
    let yunet_score = (0.65 - (a.min_score - 4.0) * 0.0375).clamp(0.3, 0.75);
    let default_side = match (kind, is_video) {
        (det::Kind::Yunet, true) => 960,
        (det::Kind::Yunet, false) => 960,
        (_, true) => 800,
        (_, false) => d.max_side,
    };
    Ok(Setup {
        detect: det::DetSpec {
            pico: DetectParams {
                min_face: a.min_face,
                min_score: a.min_score,
                max_side: a.detect_size.unwrap_or(default_side),
                ..d
            },
            kind,
            model,
            scales: buram_core::yunet::DEFAULT_SCALES.to_vec(),
            yunet_score,
            min_face: a.min_face,
        },
        censor: CensorOptions {
            mode,
            shape,
            padding: a.pad,
            strength: a.strength,
            allow_insecure: a.allow_insecure,
        },
        seed,
    })
}

fn is_image(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .map(|e| IMAGE_EXTS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

fn default_output(input: &Path) -> PathBuf {
    let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let ext = input.extension().and_then(|s| s.to_str()).unwrap_or("png");
    input.with_file_name(format!("{stem}.buram.{ext}"))
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !args.input.exists() {
        bail!("input not found: {}", args.input.display());
    }
    let image = is_image(&args.input);
    let setup = build_setup(&args, !image)?;
    let out = args
        .output
        .clone()
        .unwrap_or_else(|| default_output(&args.input));
    if !args.list && out.exists() && !args.force {
        bail!("{} exists; pass -y to overwrite", out.display());
    }
    if same_file(&args.input, &out) {
        bail!("output would overwrite the input");
    }
    if image {
        image_io::run(&args, &setup, &out)
    } else {
        video::run(&args, &setup, &out)
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

// Accessors used by the sub-modules (keeps `Args` fields private to main).
impl Args {
    pub fn input(&self) -> &Path {
        &self.input
    }
    pub fn list(&self) -> bool {
        self.list
    }
    pub fn quiet(&self) -> bool {
        self.quiet
    }
    pub fn stride(&self, kind: det::Kind) -> u32 {
        self.stride
            .unwrap_or(if kind == det::Kind::Accurate { 1 } else { 2 })
            .max(1)
    }
    pub fn hi_every(&self, kind: det::Kind) -> u32 {
        if kind == det::Kind::Accurate {
            self.hi_every.unwrap_or(2).max(1)
        } else {
            1
        }
    }
    pub fn export_tracks(&self) -> Option<&Path> {
        self.export_tracks.as_deref()
    }
    pub fn tracks(&self) -> Option<&Path> {
        self.tracks.as_deref()
    }
    pub fn hold(&self) -> Option<u32> {
        self.hold
    }
    pub fn encoder(&self, ext: &str) -> &str {
        match (&self.encoder, ext) {
            (Some(e), _) => e,
            (None, "webm") => "libvpx-vp9",
            (None, _) => "libx264",
        }
    }
    pub fn crf(&self) -> u32 {
        self.crf
    }
    pub fn threads(&self) -> usize {
        // The accurate detector is memory-bandwidth bound: more than 4 threads is slower and
        // costs ~50 MB RSS each, so the default is capped. `-j` overrides.
        self.threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(4)
            })
            .max(1)
    }
}
