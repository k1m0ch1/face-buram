//! buram-core: face detection + irreversible censoring (no I/O, wasm-safe).

pub mod censor;
pub mod geom;
pub mod onnx;
pub mod pico;
pub mod scene;
pub mod tracker;
pub mod yunet;

pub use censor::{Censor, CensorError, CensorOptions, Mode, Shape};
pub use geom::FaceBox;
pub use pico::{DetectParams, PicoDetector};
pub use scene::SceneCutDetector;
pub use tracker::{Plan, PlanTrack, Tracker, TrackerConfig};
pub use yunet::{MultiYuNet, YuNet, YuNetParams};

/// Crate version, for `--version` strings and the web UI footer.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
