//! wasm-bindgen API over `buram-core`.
//!
//! Boxes cross the boundary as flat `Float32Array`s: `[x, y, w, h, score, x, y, ...]`.
//! Frames live in a buffer owned by [`Engine`] (`frame_ptr`): JS writes pixels straight into
//! wasm memory (`VideoFrame.copyTo` / `getImageData` → `new Uint8Array(memory.buffer, ptr, len)`),
//! so no per-frame allocation or copy happens on the Rust side. Re-create the typed-array view
//! after any call that may grow memory.

use buram_core::{
    Censor, CensorOptions, DetectParams, FaceBox, Mode, PicoDetector, Plan, Shape, Tracker,
    TrackerConfig, YuNet,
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
    yunet: Option<YuNet>,
    use_yunet: bool,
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
            yunet: None,
            use_yunet: false,
            censor: Censor::new(seed),
            opts: CensorOptions::default(),
            buf: Vec::new(),
            fw: 0,
            fh: 0,
        })
    }

    /// Load the optional YuNet ONNX model (downloaded by the page after asking the user).
    /// Fails if the bytes are not a YuNet model; the PICO detector stays active until
    /// `use_accurate(true)`.
    pub fn load_yunet(&mut self, onnx: &[u8]) -> Result<(), JsError> {
        self.yunet = Some(YuNet::load(onnx).map_err(|e| err(e.to_string()))?);
        Ok(())
    }

    pub fn has_yunet(&self) -> bool {
        self.yunet.is_some()
    }

    /// Switch between PICO (`false`, default, embedded) and YuNet (`true`, needs `load_yunet`).
    pub fn use_accurate(&mut self, on: bool) -> Result<(), JsError> {
        if on && self.yunet.is_none() {
            return Err(err("the accurate detector model is not loaded"));
        }
        self.use_yunet = on;
        Ok(())
    }

    /// Detector tuning. `max_side = 0` disables downscaling.
    pub fn set_detect(&mut self, min_face: f32, min_score: f32, max_side: u32) {
        if let Some(y) = self.yunet.as_mut() {
            // PICO scores are cluster sums (~4..12); map the UI threshold onto YuNet's 0..1 score.
            y.params.score = (0.65 - (min_score - 4.0) * 0.0375).clamp(0.3, 0.75);
            y.params.min_face = min_face.min(20.0);
            y.params.input_side = max_side.clamp(320, 640);
        }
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

    /// Size `[w, h]` the detector wants frames scaled to (for `detect_scaled`).
    pub fn detect_size(&self, w: u32, h: u32) -> Vec<u32> {
        let (a, b) = match (self.use_yunet, self.yunet.as_ref()) {
            (true, Some(y)) => y.detect_size(w, h),
            _ => self.det.detect_size(w, h),
        };
        vec![a, b]
    }

    /// Detect on a full-size RGBA image passed by value (simple path; one copy into wasm).
    pub fn detect(&mut self, rgba: &[u8], w: u32, h: u32) -> Result<Vec<f32>, JsError> {
        if rgba.len() != (w as usize) * (h as usize) * 4 {
            return Err(err("rgba length != w*h*4"));
        }
        self.detect_any(rgba, w, h)
    }

    /// Detect using the engine frame buffer (see `frame_ptr`), which must hold the full frame.
    pub fn detect_frame(&mut self) -> Vec<f32> {
        let f = core::mem::take(&mut self.buf);
        let out = self.detect_any(&f, self.fw, self.fh);
        self.buf = f;
        out.unwrap_or_default()
    }

    /// Detect using the frame buffer holding a frame already scaled to `detect_size(src_w, src_h)`;
    /// boxes come back in source coordinates.
    pub fn detect_scaled(&mut self, src_w: u32, src_h: u32) -> Vec<f32> {
        let f = core::mem::take(&mut self.buf);
        let out = match (self.use_yunet, self.yunet.as_mut()) {
            (true, Some(y)) => y
                .detect_rgba_scaled(&f, self.fw, self.fh, src_w, src_h)
                .unwrap_or_default(),
            _ => self
                .det
                .detect_rgba_scaled(&f, self.fw, self.fh, src_w, src_h),
        };
        self.buf = f;
        to_flat(&out)
    }

    fn detect_any(&mut self, rgba: &[u8], w: u32, h: u32) -> Result<Vec<f32>, JsError> {
        match (self.use_yunet, self.yunet.as_mut()) {
            (true, Some(y)) => Ok(to_flat(
                &y.detect_rgba(rgba, w, h).map_err(|e| err(e.to_string()))?,
            )),
            _ => Ok(to_flat(&self.det.detect_rgba(rgba, w, h))),
        }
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

/// Video tracker. Feed per-frame detections, then `finish()` into a `FramePlan`.
#[wasm_bindgen]
pub struct VideoTracker {
    inner: Option<Tracker>,
}

#[wasm_bindgen]
impl VideoTracker {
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

    /// Push one frame's detections (flat boxes; empty array for skipped frames).
    /// Returns the causal boxes for that frame.
    pub fn push(&mut self, boxes: &[f32]) -> Result<Vec<f32>, JsError> {
        let t = self.inner.as_mut().ok_or_else(|| err("tracker finished"))?;
        Ok(to_flat(&t.push(&to_boxes(boxes))))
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
