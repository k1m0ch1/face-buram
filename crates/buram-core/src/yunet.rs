//! YuNet face detector (libfacedetection / OpenCV zoo `face_detection_yunet_2023mar.onnx`,
//! MIT). A ~230 KB conv net, noticeably better than PICO on turned / small / blurred faces.
//!
//! Optional: the model is **not** embedded. The browser asks the user before downloading it,
//! the CLI takes `--model path.onnx`.
//!
//! Pre-processing follows OpenCV: BGR, raw 0..255 floats (no mean/std), planar NCHW, size a
//! multiple of 32. Decoding per stride s ∈ {8,16,32}: score = sqrt(cls·obj);
//! box centre = (col + dx)·s, size = exp(dw)·s.

use crate::geom::FaceBox;
use crate::onnx::{Model, OnnxError, Runner};

/// The YuNet model bytes embedded in the binary (CLI). Only with the `embedded-yunet` feature.
#[cfg(feature = "embedded-yunet")]
pub fn embedded_model() -> &'static [u8] {
    include_bytes!("../models/yunet.onnx")
}

pub struct YuNet {
    model: Model,
    runner: Runner,
    input: Vec<f32>,
    pub params: YuNetParams,
}

#[derive(Clone, Debug)]
pub struct YuNetParams {
    /// Longer side the frame is scaled to (rounded up to ×32). Smaller = faster, misses small faces.
    pub input_side: u32,
    /// Minimum score. Lower = more sensitive.
    pub score: f32,
    pub nms_iou: f32,
    /// Smallest face side in source pixels.
    pub min_face: f32,
    /// Run the net in horizontal bands of at most this many (scaled) rows to bound scratch memory.
    /// 0 = whole frame at once.
    pub max_tile_rows: u32,
}

impl Default for YuNetParams {
    fn default() -> Self {
        Self {
            input_side: 480,
            score: 0.5,
            nms_iou: 0.3,
            min_face: 16.0,
            max_tile_rows: 0,
        }
    }
}

const STRIDES: [usize; 3] = [8, 16, 32];

impl YuNet {
    pub fn load(onnx: &[u8]) -> Result<Self, OnnxError> {
        let model = Model::parse(onnx)?;
        let names = model.output_names();
        for kind in ["cls", "obj", "bbox"] {
            for s in STRIDES {
                let want = format!("{kind}_{s}");
                if !names.contains(&want.as_str()) {
                    return Err(OnnxError(format!(
                        "this does not look like YuNet (missing output '{want}')"
                    )));
                }
            }
        }
        Ok(Self {
            model,
            runner: Runner::default(),
            input: Vec::new(),
            params: YuNetParams::default(),
        })
    }

    /// Scale factor applied to a `w`×`h` frame before the net (long side → `input_side`).
    fn scale_for(&self, w: u32, h: u32) -> f32 {
        self.params.input_side.max(64) as f32 / w.max(h).max(1) as f32
    }

    /// Network input size (×32, padded) and the scale used for a `w`×`h` frame.
    pub fn net_size(&self, w: u32, h: u32) -> (u32, u32, f32) {
        let scale = self.scale_for(w, h);
        let nw = ((w as f32 * scale).round() as u32).max(32).div_ceil(32) * 32;
        let nh = ((h as f32 * scale).round() as u32).max(32).div_ceil(32) * 32;
        (nw, nh, scale)
    }

    /// Size a caller should pre-scale a `w`×`h` frame to (never upscales) so that
    /// [`YuNet::detect_rgba_scaled`] does no further resampling work.
    pub fn detect_size(&self, w: u32, h: u32) -> (u32, u32) {
        let s = self.scale_for(w, h).min(1.0);
        (
            ((w as f32 * s).round() as u32).max(1),
            ((h as f32 * s).round() as u32).max(1),
        )
    }

    /// Detect on an RGBA frame already scaled to [`YuNet::detect_size`] from a
    /// `src_w`×`src_h` source. Boxes are returned in source pixels.
    pub fn detect_rgba_scaled(
        &mut self,
        rgba: &[u8],
        w: u32,
        h: u32,
        src_w: u32,
        src_h: u32,
    ) -> Result<Vec<FaceBox>, OnnxError> {
        let mut v = self.detect_rgba(rgba, w, h)?;
        let (sx, sy) = (
            src_w as f32 / w.max(1) as f32,
            src_h as f32 / h.max(1) as f32,
        );
        for b in &mut v {
            b.x *= sx;
            b.y *= sy;
            b.w *= sx;
            b.h *= sy;
        }
        Ok(v)
    }

    /// Detect on an RGBA frame. Boxes are in source pixels.
    pub fn detect_rgba(&mut self, rgba: &[u8], w: u32, h: u32) -> Result<Vec<FaceBox>, OnnxError> {
        if rgba.len() != (w as usize) * (h as usize) * 4 {
            return Err(OnnxError("rgba length mismatch".into()));
        }
        if w == 0 || h == 0 {
            return Ok(Vec::new());
        }
        let (nw, nh, scale) = self.net_size(w, h);
        let (nwu, nhu) = (nw as usize, nh as usize);
        let dw = ((w as f32 * scale).round() as usize).clamp(1, nwu);
        let dh = ((h as f32 * scale).round() as usize).clamp(1, nhu);
        let (wu, hu) = (w as usize, h as usize);
        // Tall inputs run in overlapping horizontal bands so the scratch memory stays bounded.
        let tile = if self.params.max_tile_rows == 0 {
            nhu
        } else {
            (self.params.max_tile_rows as usize).max(256).div_ceil(32) * 32
        };
        let overlap = 96usize;
        let mut cands: Vec<FaceBox> = Vec::new();
        let mut y0n = 0usize; // band start, net rows (multiple of 32)
        loop {
            let bh = tile.min(nhu - y0n); // band height (multiple of 32 since nhu and y0n are)
                                          // area-average resample straight into planar BGR; padding stays 0
            self.input.clear();
            self.input.resize(3 * nwu * bh, 0.0);
            for ry in 0..bh {
                let dy = y0n + ry;
                if dy >= dh {
                    break;
                }
                let y0 = dy * hu / dh;
                let y1 = ((dy + 1) * hu / dh).max(y0 + 1).min(hu);
                for dx in 0..dw {
                    let x0 = dx * wu / dw;
                    let x1 = ((dx + 1) * wu / dw).max(x0 + 1).min(wu);
                    let mut sum = [0u32; 3];
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let p = (y * wu + x) * 4;
                            sum[0] += rgba[p] as u32;
                            sum[1] += rgba[p + 1] as u32;
                            sum[2] += rgba[p + 2] as u32;
                        }
                    }
                    let cnt = ((y1 - y0) * (x1 - x0)) as f32;
                    let o = ry * nwu + dx;
                    self.input[o] = sum[2] as f32 / cnt; // B
                    self.input[nwu * bh + o] = sum[1] as f32 / cnt; // G
                    self.input[2 * nwu * bh + o] = sum[0] as f32 / cnt; // R
                }
            }
            let out = self.runner.run(&self.model, [1, 3, bh, nwu], &self.input)?;
            for s in STRIDES {
                let cols = nwu / s;
                let (cls, obj, bb) = (
                    out.get(&format!("cls_{s}")),
                    out.get(&format!("obj_{s}")),
                    out.get(&format!("bbox_{s}")),
                );
                let (Some(cls), Some(obj), Some(bb)) = (cls, obj, bb) else {
                    return Err(OnnxError("missing detector outputs".into()));
                };
                let n = cls.1.len();
                if obj.1.len() != n || bb.1.len() != n * 4 {
                    return Err(OnnxError("unexpected output sizes".into()));
                }
                for i in 0..n {
                    let score = (cls.1[i].clamp(0.0, 1.0) * obj.1[i].clamp(0.0, 1.0)).sqrt();
                    if score < self.params.score {
                        continue;
                    }
                    let (r, c) = (i / cols, i % cols);
                    let b = &bb.1[i * 4..i * 4 + 4];
                    let sf = s as f32;
                    let (cx, cy) = ((c as f32 + b[0]) * sf, (r as f32 + b[1]) * sf + y0n as f32);
                    let (bw, bh_) = (b[2].exp() * sf, b[3].exp() * sf);
                    // in a band, keep a detection only if its centre is not in the overlap
                    // zone shared with a neighbouring band (that band sees it better)
                    if tile < nhu {
                        let top_cut = if y0n > 0 { y0n + overlap / 2 } else { 0 };
                        let bot_cut = if y0n + bh < nhu {
                            y0n + bh - overlap / 2
                        } else {
                            nhu
                        };
                        if (cy as usize) < top_cut || (cy as usize) >= bot_cut {
                            continue;
                        }
                    }
                    let inv = 1.0 / scale;
                    let fb = FaceBox::new(
                        (cx - bw * 0.5) * inv,
                        (cy - bh_ * 0.5) * inv,
                        bw * inv,
                        bh_ * inv,
                        score * 100.0, // scale to the PICO-ish score range used by the tracker
                    );
                    if fb.w >= self.params.min_face && fb.h >= self.params.min_face {
                        cands.push(fb);
                    }
                }
            }
            self.runner.recycle(out);
            if y0n + bh >= nhu {
                break;
            }
            y0n += bh - overlap.div_ceil(32) * 32; // next band overlaps by >= `overlap` rows
        }
        Ok(nms(cands, self.params.nms_iou))
    }
}

/// Scales (long side in px) used by the multi-scale "accurate" detector. Small faces need the big
/// scale, large / close faces the small one; a real face fires at several scales at once.
pub const DEFAULT_SCALES: [u32; 3] = [480, 960, 1920];

/// Detections below this YuNet score (0..100) are never reported, even to the tracker.
pub const MULTI_FLOOR: f32 = 25.0;

/// Multi-scale YuNet: runs the net at several input sizes, tags every box with how many *other*
/// scales found the same face (`FaceBox::agree`) and merges them. Agreement is the best cheap
/// discriminator between faces and face-shaped clutter (food, wall sockets, hands): the
/// tracker only *seeds* tracks from boxes that several scales agree on.
pub struct MultiYuNet {
    net: YuNet,
    pub scales: Vec<u32>,
    pub floor: f32,
    pub merge_iou: f32,
}

impl MultiYuNet {
    pub fn load(onnx: &[u8]) -> Result<Self, OnnxError> {
        let mut net = YuNet::load(onnx)?;
        net.params.score = MULTI_FLOOR / 100.0;
        net.params.min_face = 12.0;
        net.params.max_tile_rows = 256;
        Ok(Self {
            net,
            scales: DEFAULT_SCALES.to_vec(),
            floor: MULTI_FLOOR,
            merge_iou: 0.4,
        })
    }

    /// Keep only boxes worth censoring on a *still image* (no tracker to vote): several scales
    /// agree, or one scale is very confident. Giant boxes (> 90 % of the short side) need
    /// agreement too. `w`,`h` = image size.
    pub fn filter_still(boxes: Vec<FaceBox>, w: u32, h: u32) -> Vec<FaceBox> {
        let min_dim = w.min(h) as f32;
        boxes
            .into_iter()
            .filter(|b| {
                let ok = (b.agree >= 2 && b.score >= 40.0)
                    || (b.agree >= 1 && b.score >= 50.0)
                    || b.score >= 75.0;
                ok && (b.w <= 0.9 * min_dim || b.agree >= 2)
            })
            .collect()
    }

    /// Detect on an RGBA frame of `w`×`h` that is a downscaled copy of a `src_w`×`src_h` source;
    /// boxes come back in source pixels.
    pub fn detect_rgba_scaled(
        &mut self,
        rgba: &[u8],
        (w, h): (u32, u32),
        (src_w, src_h): (u32, u32),
        full: bool,
    ) -> Result<Vec<FaceBox>, OnnxError> {
        let mut v = self.detect_rgba_opt(rgba, w, h, full)?;
        let (sx, sy) = (
            src_w as f32 / w.max(1) as f32,
            src_h as f32 / h.max(1) as f32,
        );
        for b in &mut v {
            b.x *= sx;
            b.y *= sy;
            b.w *= sx;
            b.h *= sy;
        }
        Ok(v)
    }

    /// Detect on a full-size RGBA frame. Boxes are in source pixels, sorted best first
    /// (more agreeing scales, then higher score).
    pub fn detect_rgba(&mut self, rgba: &[u8], w: u32, h: u32) -> Result<Vec<FaceBox>, OnnxError> {
        self.detect_rgba_opt(rgba, w, h, true)
    }

    /// Like [`MultiYuNet::detect_rgba`]; with `full == false` the single most expensive (largest)
    /// scale is skipped. Video callers alternate `full` between frames (the tracker bridges the
    /// frames in between), which makes the accurate detector much faster at nearly equal recall.
    pub fn detect_rgba_opt(
        &mut self,
        rgba: &[u8],
        w: u32,
        h: u32,
        full: bool,
    ) -> Result<Vec<FaceBox>, OnnxError> {
        let mut per: Vec<Vec<FaceBox>> = Vec::with_capacity(self.scales.len());
        let biggest = self.scales.iter().copied().max().unwrap_or(0);
        // Scales skipped because the frame is too small for them cannot disagree with anything,
        // so a box every scale that *did* run agrees on is credited with their votes. Without
        // this, frames below ~1500 px could never reach the agreement the tracker demands and
        // every track was rejected (F1-01).
        let mut too_big = 0usize;
        let mut ran = 0usize;
        for &side in &self.scales {
            // scales larger than the frame add nothing but cost
            if side > w.max(h) * 5 / 4 && !per.is_empty() {
                too_big += 1;
                per.push(Vec::new());
                continue;
            }
            if !full && side == biggest && self.scales.len() > 1 {
                per.push(Vec::new());
                continue;
            }
            self.net.params.input_side = side;
            per.push(self.net.detect_rgba(rgba, w, h)?);
            ran += 1;
        }
        let mut all: Vec<FaceBox> = Vec::new();
        for (i, list) in per.iter().enumerate() {
            for b in list {
                if b.score < self.floor {
                    continue;
                }
                let agree = per
                    .iter()
                    .enumerate()
                    .filter(|(j, other)| {
                        *j != i
                            && other
                                .iter()
                                .any(|o| o.score >= self.floor && o.iou(b) > 0.4)
                    })
                    .count();
                let agree = if agree + 1 >= ran {
                    agree + too_big
                } else {
                    agree
                };
                all.push(b.with_agree(agree.min(255) as u8));
            }
        }
        all.sort_by(|a, b| b.agree.cmp(&a.agree).then(b.score.total_cmp(&a.score)));
        let mut keep: Vec<FaceBox> = Vec::new();
        for b in all {
            if keep.iter().all(|k| k.iou(&b) <= self.merge_iou) {
                keep.push(b);
            }
        }
        Ok(keep)
    }
}

fn nms(mut c: Vec<FaceBox>, iou: f32) -> Vec<FaceBox> {
    c.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<FaceBox> = Vec::new();
    for b in c {
        if keep.iter().all(|k| k.iou(&b) <= iou) {
            keep.push(b);
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_keeps_best_of_overlaps() {
        let a = FaceBox::new(0.0, 0.0, 10.0, 10.0, 90.0);
        let b = FaceBox::new(1.0, 1.0, 10.0, 10.0, 80.0);
        let c = FaceBox::new(50.0, 50.0, 10.0, 10.0, 70.0);
        let k = nms(vec![b, c, a], 0.3);
        assert_eq!(k.len(), 2);
        assert_eq!(k[0].score, 90.0);
    }

    #[test]
    fn rejects_non_yunet() {
        assert!(YuNet::load(b"hello").is_err());
    }
}
