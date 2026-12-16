//! wasm-bindgen API over `buram-core`.
//!
//! Boxes cross the boundary as flat `Float32Array`s: `[x, y, w, h, score, x, y, ...]`.
//! Frames live in a buffer owned by [`Engine`] (`frame_ptr`): JS writes pixels straight into
//! wasm memory (`VideoFrame.copyTo` / `getImageData` → `new Uint8Array(memory.buffer, ptr, len)`),
//! so no per-frame allocation or copy happens on the Rust side. Re-create the typed-array view
//! after any call that may grow memory.

use buram_core::{
    Censor, CensorOptions, DetectParams, FaceBox, Mode, MultiYuNet, PicoDetector, Plan, Shape,
    Tracker, TrackerConfig,
};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn version() -> String {
    buram_core::VERSION.to_string()
}

fn err(s: impl Into<String>) -> JsError {
    JsError::new(&s.into())
}

fn to_boxes(flat: &[f32]) -> Vec<FaceBox> {
    flat.chunks_exact(5)
        .map(|c| FaceBox::new(c[0], c[1], c[2], c[3], c[4]))
        .collect()
}

fn to_boxes6(flat: &[f32]) -> Vec<FaceBox> {
    flat.chunks_exact(6)
        .map(|c| FaceBox::new(c[0], c[1], c[2], c[3], c[4]).with_agree(c[5] as u8))
        .collect()
}

/// `[x, y, w, h, score, agree]` per box (detector → tracker).
fn to_flat6(boxes: &[FaceBox]) -> Vec<f32> {
    let mut v = Vec::with_capacity(boxes.len() * 6);
    for b in boxes {
        v.extend_from_slice(&[b.x, b.y, b.w, b.h, b.score, b.agree as f32]);
    }
    v
}

fn to_flat(boxes: &[FaceBox]) -> Vec<f32> {
    let mut v = Vec::with_capacity(boxes.len() * 5);
    for b in boxes {
        v.extend_from_slice(&[b.x, b.y, b.w, b.h, b.score]);
    }
    v
}

#[wasm_bindgen]
pub struct Engine {
    det: PicoDetector,
    /// Multi-scale YuNet; the model is embedded in this wasm (no download).
    multi: MultiYuNet,
    use_accurate: bool,
    /// Still-image strictness for the accurate detector: 0 normal, 1 safe (default), 2 very safe.
    still_level: u8,
    censor: Censor,
    opts: CensorOptions,
    buf: Vec<u8>,
    fw: u32,
    fh: u32,
}

#[wasm_bindgen]
impl Engine {
    /// `seed`: 32 bytes from `crypto.getRandomValues` (never derived from image data).
    #[wasm_bindgen(constructor)]
    pub fn new(seed: &[u8]) -> Result<Engine, JsError> {
        let seed: [u8; 32] = seed
            .try_into()
            .map_err(|_| err("seed must be exactly 32 random bytes"))?;
        Ok(Engine {
            det: PicoDetector::new(),
            multi: MultiYuNet::load(buram_core::yunet::embedded_model())
                .map_err(|e| err(e.to_string()))?,
            use_accurate: true,
            still_level: 1,
            censor: Censor::new(seed),
            opts: CensorOptions::default(),
            buf: Vec::new(),
            fw: 0,
            fh: 0,
        })
    }

    /// Switch between the accurate multi-scale YuNet (`true`, default) and PICO (`false`).
    pub fn use_accurate(&mut self, on: bool) {
        self.use_accurate = on;
    }

    /// Strictness for still images: 0 = fewer false boxes, 1 = safe (default), 2 = very safe
    /// (also covers doubtful boxes).
    pub fn set_still_level(&mut self, level: u8) {
        self.still_level = level.min(2);
    }

    /// Scales (longest side, px) the accurate detector runs at.
    pub fn set_scales(&mut self, scales: &[u32]) {
        if !scales.is_empty() {
            self.multi.scales = scales.to_vec();
        }
    }

    /// Detector tuning for PICO. `max_side = 0` disables downscaling.
    pub fn set_detect(&mut self, min_face: f32, min_score: f32, max_side: u32) {
        self.det.params = DetectParams {
            min_face,
            min_score,
            max_side,
            ..DetectParams::default()
        };
    }

    /// `mode`: solid | noise | synthetic-blur | emoji | pixelate | blur. Reversible modes
    /// (`pixelate`, `blur`) fail unless `allow_insecure` is true.
    #[allow(clippy::too_many_arguments)]
    pub fn set_options(
        &mut self,
        mode: &str,
        r: u8,
        g: u8,
        b: u8,
        ellipse: bool,
        padding: f32,
        strength: f32,
        allow_insecure: bool,
    ) -> Result<(), JsError> {
        let mut m = Mode::parse(mode).ok_or_else(|| err(format!("unknown mode '{mode}'")))?;
        if let Mode::Solid(_) = m {
            m = Mode::Solid([r, g, b]);
        }
        if !m.is_secure() && !allow_insecure {
            return Err(err(format!(
                "mode '{mode}' is reversible; enable the insecure toggle to use it"
            )));
        }
        self.opts = CensorOptions {
            mode: m,
            shape: if ellipse { Shape::Ellipse } else { Shape::Rect },
            padding,
            strength,
            allow_insecure,
        };
        Ok(())
    }

    /// Size `[w, h]` the detector wants frames scaled to (for `detect_scaled`). The accurate
    /// detector scales internally, so it wants the frame at `max_side` (its largest scale).
    pub fn detect_size(&self, w: u32, h: u32) -> Vec<u32> {
        if self.use_accurate {
            let side = self.multi.scales.iter().copied().max().unwrap_or(960) as f32;
            let s = (side / w.max(h).max(1) as f32).min(1.0);
            return vec![
                ((w as f32 * s).round() as u32).max(1),
                ((h as f32 * s).round() as u32).max(1),
            ];
        }
        let (a, b) = self.det.detect_size(w, h);
        vec![a, b]
    }

    /// Detect faces in a full-size RGBA still image passed by value. Boxes `[x,y,w,h,score]`.
    pub fn detect(&mut self, rgba: &[u8], w: u32, h: u32) -> Result<Vec<f32>, JsError> {
        if rgba.len() != (w as usize) * (h as usize) * 4 {
            return Err(err("rgba length != w*h*4"));
        }
        if self.use_accurate {
            let all = self
                .multi
                .detect_rgba(rgba, w, h)
                .map_err(|e| err(e.to_string()))?;
            let kept = match self.still_level {
                2 => all.into_iter().filter(|b| b.score >= 30.0).collect(),
                0 => MultiYuNet::filter_still(all, w, h)
                    .into_iter()
                    .filter(|b| b.agree >= 2 || b.score >= 75.0)
                    .collect(),
                _ => MultiYuNet::filter_still(all, w, h),
            };
            return Ok(to_flat(&kept));
        }
        Ok(to_flat(&self.det.detect_rgba(rgba, w, h)))
    }

    /// Detect using the frame buffer holding a frame already scaled to `detect_size(src_w, src_h)`;
    /// boxes `[x,y,w,h,score,agree]` in source coordinates. `full = false` skips the most
    /// expensive scale (alternate between frames; the tracker bridges the rest).
    pub fn detect_scaled(&mut self, src_w: u32, src_h: u32, full: bool) -> Vec<f32> {
        let f = core::mem::take(&mut self.buf);
        let out = if self.use_accurate {
            self.multi
                .detect_rgba_scaled(&f, (self.fw, self.fh), (src_w, src_h), full)
                .unwrap_or_default()
        } else {
            self.det
                .detect_rgba_scaled(&f, self.fw, self.fh, src_w, src_h)
        };
        self.buf = f;
        to_flat6(&out)
    }

    /// (Re)size the frame buffer to `w*h*4` bytes and return its address in wasm memory.
    pub fn frame_ptr(&mut self, w: u32, h: u32) -> *mut u8 {
        if (w, h) != (self.fw, self.fh) {
            self.fw = w;
            self.fh = h;
            self.buf.clear();
            self.buf.resize((w as usize) * (h as usize) * 4, 0);
        }
        self.buf.as_mut_ptr()
    }

    pub fn frame_len(&self) -> usize {
        self.buf.len()
    }

    /// Censor the frame buffer in place.
    pub fn censor_frame(&mut self, boxes: &[f32]) -> Result<(), JsError> {
        self.censor
            .censor(
                &mut self.buf,
                self.fw,
                self.fh,
                &to_boxes(boxes),
                &self.opts,
            )
            .map_err(|e| err(e.to_string()))
    }

    /// Censor a caller-provided RGBA buffer in place (simple path for still images).
    pub fn censor(
        &mut self,
        rgba: &mut [u8],
        w: u32,
        h: u32,
        boxes: &[f32],
    ) -> Result<(), JsError> {
        self.censor
            .censor(rgba, w, h, &to_boxes(boxes), &self.opts)
            .map_err(|e| err(e.to_string()))
    }
}

/// Scene-cut detector for the scan pass (RGBA frames of any size, e.g. the scaled scan frames).
#[wasm_bindgen]
pub struct CutDetector {
    inner: buram_core::SceneCutDetector,
}

#[wasm_bindgen]
impl CutDetector {
    #[wasm_bindgen(constructor)]
    pub fn new() -> CutDetector {
        CutDetector {
            inner: buram_core::SceneCutDetector::default(),
        }
    }

    /// Feed the engine's current frame buffer; `true` when this frame starts a new scene.
    pub fn push_engine_frame(&mut self, eng: &Engine) -> bool {
        self.inner.push_rgba(&eng.buf, eng.fw, eng.fh)
    }
}

impl Default for CutDetector {
    fn default() -> Self {
        Self::new()
    }
}

/// Video tracker. Feed per-frame detections, then `finish()` into a `FramePlan`.
#[wasm_bindgen]
pub struct VideoTracker {
    inner: Option<Tracker>,
}

#[wasm_bindgen]
impl VideoTracker {
    /// Tracker for PICO detections.
    #[wasm_bindgen(constructor)]
    pub fn new(fps: f32, hold_frames: u32, stride: u32) -> VideoTracker {
        let cfg = TrackerConfig {
            hold_before: hold_frames,
            hold_after: hold_frames,
            max_gap: (fps * 1.5).ceil() as u32 + stride,
            ..TrackerConfig::default()
        };
        VideoTracker {
            inner: Some(Tracker::new(cfg)),
        }
    }

    /// Tracker tuned for the accurate multi-scale detector (same config as the CLI).
    /// `min_dim` = shorter frame side in px.
    pub fn accurate(fps: f32, stride: u32, min_dim: u32) -> VideoTracker {
        VideoTracker {
            inner: Some(Tracker::new(TrackerConfig::accurate(fps, stride, min_dim))),
        }
    }

    /// Declare that the next pushed frame starts a new scene (hard cut).
    pub fn mark_cut(&mut self) {
        if let Some(t) = self.inner.as_mut() {
            t.mark_cut();
        }
    }

    /// Push one frame's detections (flat boxes of 6 floats `[x,y,w,h,score,agree]`; empty array
    /// for skipped frames). Returns the causal boxes (5 floats each) for that frame.
    pub fn push(&mut self, boxes: &[f32]) -> Result<Vec<f32>, JsError> {
        let t = self.inner.as_mut().ok_or_else(|| err("tracker finished"))?;
        Ok(to_flat(&t.push(&to_boxes6(boxes))))
    }

    /// Finish into editable tracks (for a review step) instead of a frame plan.
    pub fn finish_tracks(&mut self) -> Result<TrackSet, JsError> {
        let t = self.inner.take().ok_or_else(|| err("tracker finished"))?;
        Ok(TrackSet {
            tracks: t.finish_tracks(),
        })
    }

    pub fn finish(&mut self) -> Result<FramePlan, JsError> {
        let t = self.inner.take().ok_or_else(|| err("tracker finished"))?;
        Ok(FramePlan { plan: t.finish() })
    }
}

#[wasm_bindgen]
pub struct FramePlan {
    plan: Plan,
}

#[wasm_bindgen]
impl FramePlan {
    pub fn frames(&self) -> usize {
        self.plan.frames()
    }

    pub fn total_boxes(&self) -> usize {
        self.plan.total_boxes()
    }

    /// Flat boxes to censor on frame `i`.
    pub fn boxes_at(&self, i: usize) -> Vec<f32> {
        to_flat(self.plan.frame(i))
    }
}

/// Accepted face tracks of a video, one box per covered frame each.
#[wasm_bindgen]
pub struct TrackSet {
    tracks: Vec<buram_core::PlanTrack>,
}

#[wasm_bindgen]
impl TrackSet {
    pub fn count(&self) -> usize {
        self.tracks.len()
    }

    /// `[first_frame, last_frame, boxes, best_score, widest_box]` of track `i`.
    pub fn info(&self, i: usize) -> Vec<f32> {
        let Some(t) = self.tracks.get(i) else {
            return Vec::new();
        };
        let f0 = t.items.first().map_or(0, |x| x.0) as f32;
        let f1 = t.items.last().map_or(0, |x| x.0) as f32;
        let best = t.items.iter().map(|x| x.1.score).fold(0.0, f32::max);
        let wide = t.items.iter().map(|x| x.1.w).fold(0.0, f32::max);
        vec![f0, f1, t.items.len() as f32, best, wide]
    }

    /// Frame plan from the tracks not listed in `disabled`, plus manual regions
    /// `extra = [first_frame, last_frame, x, y, w, h, ...]` (same box on every frame).
    /// `frames` = total number of frames.
    pub fn build_plan(&self, frames: usize, disabled: &[u32], extra: &[f32]) -> FramePlan {
        let mut tracks: Vec<buram_core::PlanTrack> = self
            .tracks
            .iter()
            .filter(|t| !disabled.contains(&t.id))
            .cloned()
            .collect();
        for (k, e) in extra.chunks_exact(6).enumerate() {
            let (f0, f1) = (e[0].max(0.0) as u32, e[1].max(0.0) as u32);
            let b = FaceBox::new(e[2], e[3], e[4], e[5], 100.0);
            tracks.push(buram_core::PlanTrack {
                id: 1_000_000 + k as u32,
                items: (f0..=f1).map(|f| (f, b)).collect(),
            });
        }
        FramePlan {
            plan: Plan::from_tracks(frames, &tracks),
        }
    }

    /// `[frame, x, y, w, h]` per covered frame of track `i`.
    pub fn items(&self, i: usize) -> Vec<f32> {
        let mut v = Vec::new();
        if let Some(t) = self.tracks.get(i) {
            v.reserve(t.items.len() * 5);
            for (f, b) in &t.items {
                v.extend_from_slice(&[*f as f32, b.x, b.y, b.w, b.h]);
            }
        }
        v
    }
}
