//! Detector selection: multi-scale YuNet (default, embedded model), single-scale YuNet, or PICO.
use anyhow::{Context, Result};
use buram_core::{DetectParams, FaceBox, MultiYuNet, PicoDetector, YuNet};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Multi-scale YuNet with cross-scale agreement (default; model embedded in the binary).
    Accurate,
    /// Single-scale YuNet.
    Yunet,
    /// Embedded PICO cascade: fastest, weakest.
    Pico,
}

#[derive(Clone)]
pub struct DetSpec {
    pub kind: Kind,
    pub pico: DetectParams,
    /// YuNet model bytes (Accurate / Yunet).
    pub model: Option<Arc<Vec<u8>>>,
    pub yunet_score: f32,
    pub min_face: f32,
    /// Scales for `Accurate` (long side, px).
    pub scales: Vec<u32>,
}

impl DetSpec {
    pub fn load_model(path: &Option<PathBuf>) -> Result<Arc<Vec<u8>>> {
        match path {
            Some(p) => Ok(Arc::new(
                std::fs::read(p).with_context(|| format!("read {}", p.display()))?,
            )),
            None => Ok(Arc::new(buram_core::yunet::embedded_model().to_vec())),
        }
    }

    pub fn build(&self) -> Result<Det> {
        Ok(match (self.kind, &self.model) {
            (Kind::Accurate, Some(bytes)) => {
                let mut m = MultiYuNet::load(bytes)?;
                m.scales = self.scales.clone();
                Det::Multi(Box::new(m))
            }
            (Kind::Yunet, Some(bytes)) => {
                let mut y = YuNet::load(bytes)?;
                y.params.score = self.yunet_score;
                y.params.min_face = self.min_face.min(20.0);
                y.params.input_side = self.pico.max_side.clamp(320, 1920);
                Det::Yunet(Box::new(y))
            }
            _ => Det::Pico(Box::new(PicoDetector::with_params(self.pico.clone()))),
        })
    }
}

pub enum Det {
    Pico(Box<PicoDetector>),
    Yunet(Box<YuNet>),
    Multi(Box<MultiYuNet>),
}

impl Det {
    /// Size frames must be scaled to for [`Det::detect_scaled`].
    pub fn detect_size(&self, w: u32, h: u32) -> (u32, u32) {
        match self {
            Det::Pico(p) => p.detect_size(w, h),
            Det::Yunet(y) => y.detect_size(w, h),
            Det::Multi(_) => (w, h), // scales internally from the full frame
        }
    }

    /// ffmpeg pixel format + bytes per pixel of the scan frames this detector wants.
    pub fn scan_format(&self) -> (&'static str, usize) {
        match self {
            Det::Pico(_) => ("gray", 1),
            Det::Yunet(_) | Det::Multi(_) => ("rgba", 4),
        }
    }

    /// Detect on a frame already scaled to `detect_size` (format per `scan_format`).
    pub fn detect_scaled(
        &mut self,
        buf: &[u8],
        (w, h): (u32, u32),
        (sw, sh): (u32, u32),
        full: bool,
    ) -> Vec<FaceBox> {
        match self {
            Det::Pico(p) => p.detect_gray(buf, w, h, sw, sh),
            Det::Yunet(y) => y.detect_rgba_scaled(buf, w, h, sw, sh).unwrap_or_default(),
            Det::Multi(m) => m.detect_rgba_opt(buf, w, h, full).unwrap_or_default(),
        }
    }

    /// Detect on a full-size RGBA still image.
    pub fn detect_full(&mut self, rgba: &[u8], w: u32, h: u32) -> Vec<FaceBox> {
        match self {
            Det::Pico(p) => p.detect_rgba(rgba, w, h),
            Det::Yunet(y) => y.detect_rgba(rgba, w, h).unwrap_or_default(),
            Det::Multi(m) => {
                MultiYuNet::filter_still(m.detect_rgba(rgba, w, h).unwrap_or_default(), w, h)
            }
        }
    }
}
