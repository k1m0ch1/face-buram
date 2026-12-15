//! `buram` — detect faces in images and videos and censor them irreversibly.

mod det;
mod image_io;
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
    /// Face detector: `pico` (embedded, no download) or `yunet` (more accurate; needs --model)
    #[arg(long, default_value = "pico")]
    detector: String,
    /// Path to face_detection_yunet_2023mar.onnx (OpenCV zoo, MIT) for --detector yunet
    #[arg(long)]
    model: Option<PathBuf>,
    /// Detector cluster-score threshold. Lower = more sensitive (safer, more false positives)
    #[arg(long, default_value_t = 8.0)]
    min_score: f32,
    /// Detection runs on a copy whose longer side is at most this many px (0 = full size)
    #[arg(long)]
    detect_size: Option<u32>,
    /// Video: run the detector every N frames (the tracker interpolates in between)
    #[arg(long, default_value_t = 2)]
    stride: u32,
    /// Video: frames held before/after a face is seen (flash protection)
    #[arg(long, default_value_t = 12)]
    hold: u32,
    /// Video: x264/x265/... encoder passed to ffmpeg
    #[arg(long, default_value = "libx264")]
    encoder: String,
    /// Video: constant rate factor (lower = better quality)
    #[arg(long, default_value_t = 20)]
    crf: u32,
    /// Detection threads (default: all cores)
    #[arg(short = 'j', long)]
    threads: Option<usize>,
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
    let yunet = match a.detector.as_str() {
        "pico" => None,
        "yunet" => Some(det::DetSpec::load_model(&a.model)?),
        o => bail!("unknown detector '{o}' (pico | yunet)"),
    };
    // PICO threshold (cluster score ~4..12) mapped onto YuNet's 0..1 score
    let yunet_score = (0.65 - (a.min_score - 4.0) * 0.0375).clamp(0.3, 0.75);
    let default_side = match (yunet.is_some(), is_video) {
        (true, true) => 480,
        (true, false) => 640,
        (false, true) => 800,
        (false, false) => d.max_side,
    };
    Ok(Setup {
        detect: det::DetSpec {
            pico: DetectParams {
                min_face: a.min_face,
                min_score: a.min_score,
                max_side: a.detect_size.unwrap_or(default_side),
                ..d
            },
            yunet,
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
    pub fn stride(&self) -> u32 {
        self.stride.max(1)
    }
    pub fn hold(&self) -> u32 {
        self.hold
    }
    pub fn encoder(&self) -> &str {
        &self.encoder
    }
    pub fn crf(&self) -> u32 {
        self.crf
    }
    pub fn threads(&self) -> usize {
        self.threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            })
            .max(1)
    }
}
