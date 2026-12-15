//! PICO face detector (Markuš et al., arXiv:1305.4537): a cascade of decision trees whose
//! nodes compare two pixel intensities. The cascade (~240 KB) is embedded with
//! `include_bytes!`, so no model download is ever needed.
//!
//! Model: `face.detector.bin` from nenadmarkus/pico via rostyq/pico-detect (MIT), see NOTICE.md.

use crate::geom::FaceBox;

static MODEL: &[u8] = include_bytes!("../models/face.detector.bin");

#[derive(Debug)]
pub enum ModelError {
    Truncated,
    Invalid(&'static str),
}

impl core::fmt::Display for ModelError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ModelError::Truncated => write!(f, "pico model is truncated"),
            ModelError::Invalid(m) => write!(f, "invalid pico model: {m}"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Parsed cascade. Flat arrays for cache locality.
pub struct Cascade {
    depth: usize,
    ntrees: usize,
    /// per tree `2^depth - 1` nodes, each `[y0, x0, y1, x1]`.
    nodes: Vec<[i8; 4]>,
    /// per tree `2^depth` leaf values.
    leaves: Vec<f32>,
    /// per tree early-exit threshold.
    thresholds: Vec<f32>,
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ModelError> {
        if self.0.len() < n {
            return Err(ModelError::Truncated);
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn i32(&mut self) -> Result<i32, ModelError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, ModelError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

impl Cascade {
    /// Parse a pico `.bin` cascade.
    pub fn parse(bytes: &[u8]) -> Result<Self, ModelError> {
        let mut r = Reader(bytes);
        r.take(8)?; // pico header (window-size hints), unused
        let depth = r.i32()?;
        let ntrees = r.i32()?;
        if !(1..=10).contains(&depth) {
            return Err(ModelError::Invalid("depth out of range"));
        }
        if !(1..=100_000).contains(&ntrees) {
            return Err(ModelError::Invalid("tree count out of range"));
        }
        let (depth, ntrees) = (depth as usize, ntrees as usize);
        let tsize = 1usize << depth;
        let mut nodes = Vec::with_capacity(ntrees * (tsize - 1));
        let mut leaves = Vec::with_capacity(ntrees * tsize);
        let mut thresholds = Vec::with_capacity(ntrees);
        for _ in 0..ntrees {
            for _ in 0..tsize - 1 {
                let b = r.take(4)?;
                nodes.push([b[0] as i8, b[1] as i8, b[2] as i8, b[3] as i8]);
            }
            for _ in 0..tsize {
                leaves.push(r.f32()?);
            }
            thresholds.push(r.f32()?);
        }
        Ok(Self {
            depth,
            ntrees,
            nodes,
            leaves,
            thresholds,
        })
    }

    /// The embedded default face cascade.
    pub fn embedded() -> Self {
        Self::parse(MODEL).expect("embedded model is valid")
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn tree_count(&self) -> usize {
        self.ntrees
    }

    /// Classify the square window centred at `(cx, cy)` with side `size`.
    /// Returns the score (> 0 means face) or `None` when an early-exit threshold rejects it.
    #[inline]
    pub fn classify(
        &self,
        img: &[u8],
        w: usize,
        h: usize,
        cx: i32,
        cy: i32,
        size: i32,
    ) -> Option<f32> {
        let tsize = 1usize << self.depth;
        let nsize = tsize - 1;
        let (wi, hi) = (w as i32 - 1, h as i32 - 1);
        let mut acc = 0.0f32;
        for t in 0..self.ntrees {
            let tn = &self.nodes[t * nsize..(t + 1) * nsize];
            let mut idx = 1usize;
            for _ in 0..self.depth {
                let [y0, x0, y1, x1] = tn[idx - 1];
                let py0 = (cy + ((y0 as i32 * size) >> 8)).clamp(0, hi) as usize;
                let px0 = (cx + ((x0 as i32 * size) >> 8)).clamp(0, wi) as usize;
                let py1 = (cy + ((y1 as i32 * size) >> 8)).clamp(0, hi) as usize;
                let px1 = (cx + ((x1 as i32 * size) >> 8)).clamp(0, wi) as usize;
                let a = img[py0 * w + px0];
                let b = img[py1 * w + px1];
                idx = 2 * idx + (a <= b) as usize;
            }
            acc += self.leaves[t * tsize + idx - tsize];
            if acc < self.thresholds[t] {
                return None;
            }
        }
        Some(acc - self.thresholds[self.ntrees - 1])
    }
}

/// Raw (unclustered) hit in detection-image coordinates.
#[derive(Clone, Copy, Debug)]
struct Hit {
    cx: f32,
    cy: f32,
    size: f32,
    score: f32,
}

/// Tunables for [`PicoDetector`].
#[derive(Clone, Debug)]
pub struct DetectParams {
    /// Smallest face (side, in *source* pixels) to look for.
    pub min_face: f32,
    /// Largest face side, as a fraction of the shorter frame side.
    pub max_face_frac: f32,
    /// Window stride relative to window size.
    pub shift: f32,
    /// Window size growth per scale step.
    pub scale: f32,
    /// Overlap (IoU) above which raw hits are merged into one face.
    pub merge_iou: f32,
    /// Minimum summed cluster score. Lower = more sensitive (more false positives, fewer leaks).
    pub min_score: f32,
    /// Detection runs on an area-downscaled luma image whose longer side is at most this.
    /// Keeps per-frame cost bounded for large videos. `0` = no downscale.
    pub max_side: u32,
}

impl Default for DetectParams {
    fn default() -> Self {
        Self {
            min_face: 24.0,
            max_face_frac: 1.0,
            shift: 0.08,
            scale: 1.12,
            merge_iou: 0.3,
            min_score: 8.0,
            max_side: 640,
        }
    }
}

/// Face detector with reusable scratch buffers (no per-frame allocations after warm-up).
pub struct PicoDetector {
    cascade: Cascade,
    pub params: DetectParams,
    luma: Vec<u8>,
    hits: Vec<Hit>,
    used: Vec<bool>,
}

impl Default for PicoDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl PicoDetector {
    pub fn new() -> Self {
        Self::with_params(DetectParams::default())
    }

    pub fn with_params(params: DetectParams) -> Self {
        Self {
            cascade: Cascade::embedded(),
            params,
            luma: Vec::new(),
            hits: Vec::new(),
            used: Vec::new(),
        }
    }

    pub fn cascade(&self) -> &Cascade {
        &self.cascade
    }

    /// Size of the grayscale image detection runs on for a `w`×`h` source
    /// (longer side capped at `params.max_side`). Callers that already have a scaled gray
    /// frame (e.g. ffmpeg `scale,format=gray`) must produce exactly this size for
    /// [`PicoDetector::detect_gray`].
    pub fn detect_size(&self, w: u32, h: u32) -> (u32, u32) {
        let long = w.max(h);
        if self.params.max_side == 0 || long <= self.params.max_side {
            return (w, h);
        }
        let r = long as f32 / self.params.max_side as f32;
        (
            ((w as f32 / r).round() as u32).max(1),
            ((h as f32 / r).round() as u32).max(1),
        )
    }

    /// Detect faces in an RGBA8 frame (`w*h*4` bytes). Boxes are in source pixels.
    pub fn detect_rgba(&mut self, rgba: &[u8], w: u32, h: u32) -> Vec<FaceBox> {
        assert_eq!(
            rgba.len(),
            (w as usize) * (h as usize) * 4,
            "rgba length mismatch"
        );
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let (dw, dh) = self.detect_size(w, h);
        let mut luma = core::mem::take(&mut self.luma);
        downscale_luma(rgba, w, h, dw, dh, &mut luma);
        let out = self.detect_gray(&luma, dw, dh, w, h);
        self.luma = luma;
        out
    }

    /// Detect on an RGBA frame that the caller already scaled to [`PicoDetector::detect_size`]
    /// (`w`×`h`) from a `src_w`×`src_h` source. Boxes are returned in source pixels.
    pub fn detect_rgba_scaled(
        &mut self,
        rgba: &[u8],
        w: u32,
        h: u32,
        src_w: u32,
        src_h: u32,
    ) -> Vec<FaceBox> {
        assert_eq!(
            rgba.len(),
            (w as usize) * (h as usize) * 4,
            "rgba length mismatch"
        );
        let mut luma = core::mem::take(&mut self.luma);
        downscale_luma(rgba, w, h, w, h, &mut luma);
        let out = self.detect_gray(&luma, w, h, src_w, src_h);
        self.luma = luma;
        out
    }

    /// Detect on an 8-bit gray image `gw`×`gh` that is a downscaled version of a
    /// `src_w`×`src_h` frame. Boxes are returned in *source* pixels.
    pub fn detect_gray(
        &mut self,
        gray: &[u8],
        gw: u32,
        gh: u32,
        src_w: u32,
        src_h: u32,
    ) -> Vec<FaceBox> {
        assert_eq!(
            gray.len(),
            (gw as usize) * (gh as usize),
            "gray length mismatch"
        );
        if gw == 0 || gh == 0 {
            return Vec::new();
        }
        let (sx, sy) = (src_w as f32 / gw as f32, src_h as f32 / gh as f32);
        let min_size = (self.params.min_face / sx.max(sy)).max(16.0);
        let max_size = (gw.min(gh) as f32 * self.params.max_face_frac).max(min_size);
        self.scan(gray, gw as usize, gh as usize, min_size, max_size);
        self.cluster()
            .into_iter()
            .map(|b| FaceBox::new(b.x * sx, b.y * sy, b.w * sx, b.h * sy, b.score))
            .collect()
    }

    fn scan(&mut self, gray: &[u8], w: usize, h: usize, min_size: f32, max_size: f32) {
        self.hits.clear();
        let mut size = min_size;
        while size <= max_size {
            let s = size as i32;
            let step = ((size * self.params.shift) as i32).max(1);
            let half = s / 2;
            let (x_end, y_end) = (w as i32 - half, h as i32 - half);
            let mut cy = half;
            while cy <= y_end {
                let mut cx = half;
                while cx <= x_end {
                    if let Some(score) = self.cascade.classify(gray, w, h, cx, cy, s) {
                        self.hits.push(Hit {
                            cx: cx as f32,
                            cy: cy as f32,
                            size,
                            score,
                        });
                    }
                    cx += step;
                }
                cy += step;
            }
            size *= self.params.scale;
        }
    }

    /// Greedy IoU clustering: strongest hit first, merge overlapping hits, sum their scores.
    fn cluster(&mut self) -> Vec<FaceBox> {
        self.hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        self.used.clear();
        self.used.resize(self.hits.len(), false);
        let to_box = |h: &Hit| {
            FaceBox::new(
                h.cx - h.size * 0.5,
                h.cy - h.size * 0.5,
                h.size,
                h.size,
                h.score,
            )
        };
        let mut out = Vec::new();
        for i in 0..self.hits.len() {
            if self.used[i] {
                continue;
            }
            self.used[i] = true;
            let a = to_box(&self.hits[i]);
            let (mut sx, mut sy, mut ss) = (a.cx(), a.cy(), a.w);
            let mut total = a.score;
            let mut n = 1.0f32;
            for j in i + 1..self.hits.len() {
                if self.used[j] {
                    continue;
                }
                let b = to_box(&self.hits[j]);
                let iou = a.iou(&b);
                if iou > self.params.merge_iou {
                    self.used[j] = true;
                    sx += b.cx();
                    sy += b.cy();
                    ss += b.w;
                    total += b.score * iou;
                    n += 1.0;
                }
            }
            if total >= self.params.min_score {
                let (cx, cy, size) = (sx / n, sy / n, ss / n);
                out.push(FaceBox::new(
                    cx - size * 0.5,
                    cy - size * 0.5,
                    size,
                    size,
                    total,
                ));
            }
        }
        suppress_nested(&mut out);
        out
    }
}

/// Drop weaker boxes that sit (>= 80 %) inside a stronger, clearly larger box:
/// eyes / mouth / chin fire inside real faces and would only add noise.
fn suppress_nested(boxes: &mut Vec<FaceBox>) {
    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    let snapshot = boxes.clone();
    let mut i = 0;
    boxes.retain(|b| {
        let keep = !snapshot[..i].iter().any(|big| {
            if big.w < b.w * 1.3 {
                return false;
            }
            let ix = (b.x + b.w).min(big.x + big.w) - b.x.max(big.x);
            let iy = (b.y + b.h).min(big.y + big.h) - b.y.max(big.y);
            ix > 0.0 && iy > 0.0 && ix * iy >= 0.8 * b.area()
        });
        i += 1;
        keep
    });
}

/// RGBA → luma, area-averaged into a `dw`×`dh` buffer (reused). Integer BT.601 luma.
pub(crate) fn downscale_luma(rgba: &[u8], w: u32, h: u32, dw: u32, dh: u32, out: &mut Vec<u8>) {
    let (w, h, dw, dh) = (w as usize, h as usize, dw as usize, dh as usize);
    out.clear();
    out.resize(dw * dh, 0);
    let luma = |i: usize| -> u32 {
        let p = &rgba[i * 4..i * 4 + 3];
        (p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8
    };
    if dw == w && dh == h {
        for (i, o) in out.iter_mut().enumerate() {
            *o = luma(i) as u8;
        }
        return;
    }
    for dy in 0..dh {
        let y0 = dy * h / dh;
        let y1 = (((dy + 1) * h / dh).max(y0 + 1)).min(h);
        for dx in 0..dw {
            let x0 = dx * w / dw;
            let x1 = (((dx + 1) * w / dw).max(x0 + 1)).min(w);
            let mut sum = 0u32;
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    sum += luma(row + x);
                }
            }
            out[dy * dw + dx] = (sum / ((y1 - y0) * (x1 - x0)) as u32) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_model_parses() {
        let c = Cascade::embedded();
        assert_eq!(c.depth(), 6);
        assert_eq!(c.tree_count(), 468);
    }

    #[test]
    fn truncated_model_errors() {
        assert!(matches!(
            Cascade::parse(&MODEL[..100]),
            Err(ModelError::Truncated)
        ));
        assert!(Cascade::parse(&[]).is_err());
    }

    #[test]
    fn flat_image_has_no_faces() {
        let mut d = PicoDetector::new();
        let flat = vec![128u8; 200 * 200 * 4];
        assert!(d.detect_rgba(&flat, 200, 200).is_empty());
    }

    #[test]
    fn downscale_averages() {
        let mut rgba = vec![255u8; 4 * 4 * 4];
        for px in rgba.chunks_mut(4).take(8) {
            px[..3].fill(0);
        }
        let mut out = Vec::new();
        downscale_luma(&rgba, 4, 4, 2, 2, &mut out);
        assert_eq!(out.len(), 4);
        assert!(out[0] == 0 && out[2] > 250);
    }
}
