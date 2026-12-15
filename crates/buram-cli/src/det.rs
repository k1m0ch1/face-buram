//! Detector selection: embedded PICO (default) or the optional YuNet ONNX model.
use anyhow::{Context, Result};
use buram_core::{DetectParams, FaceBox, PicoDetector, YuNet};
use std::path::PathBuf;

#[derive(Clone)]
pub struct DetSpec {
    pub pico: DetectParams,
    /// `Some` = use YuNet with these model bytes.
    pub yunet: Option<std::sync::Arc<Vec<u8>>>,
    pub yunet_score: f32,
    pub min_face: f32,
}

impl DetSpec {
    pub fn load_model(path: &Option<PathBuf>) -> Result<std::sync::Arc<Vec<u8>>> {
        let p = path.as_ref().context(
            "--detector yunet needs --model <face_detection_yunet_2023mar.onnx> (see README)",
        )?;
        Ok(std::sync::Arc::new(
            std::fs::read(p).with_context(|| format!("read {}", p.display()))?,
        ))
    }

    pub fn build(&self) -> Result<Det> {
        Ok(match &self.yunet {
            Some(bytes) => {
                let mut y = YuNet::load(bytes)?;
                y.params.score = self.yunet_score;
                y.params.min_face = self.min_face.min(20.0);
                y.params.input_side = self.pico.max_side.clamp(320, 960);
                Det::Yunet(Box::new(y))
            }
            None => Det::Pico(Box::new(PicoDetector::with_params(self.pico.clone()))),
        })
    }
}

pub enum Det {
    Pico(Box<PicoDetector>),
    Yunet(Box<YuNet>),
}

impl Det {
    /// Size frames must be scaled to for [`Det::detect_scaled`].
    pub fn detect_size(&self, w: u32, h: u32) -> (u32, u32) {
        match self {
            Det::Pico(p) => p.detect_size(w, h),
            Det::Yunet(y) => y.detect_size(w, h),
        }
    }

    /// ffmpeg pixel format + bytes per pixel of the scan frames this detector wants.
    pub fn scan_format(&self) -> (&'static str, usize) {
        match self {
            Det::Pico(_) => ("gray", 1),
            Det::Yunet(_) => ("rgba", 4),
        }
    }

    /// Detect on a frame already scaled to `detect_size` (format per `scan_format`).
    pub fn detect_scaled(&mut self, buf: &[u8], w: u32, h: u32, sw: u32, sh: u32) -> Vec<FaceBox> {
        match self {
            Det::Pico(p) => p.detect_gray(buf, w, h, sw, sh),
            Det::Yunet(y) => y.detect_rgba_scaled(buf, w, h, sw, sh).unwrap_or_default(),
        }
    }

    /// Detect on a full-size RGBA image.
    pub fn detect_full(&mut self, rgba: &[u8], w: u32, h: u32) -> Vec<FaceBox> {
        match self {
            Det::Pico(p) => p.detect_rgba(rgba, w, h),
            Det::Yunet(y) => y.detect_rgba(rgba, w, h).unwrap_or_default(),
        }
    }
}
