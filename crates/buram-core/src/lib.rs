//! buram-core: face detection + irreversible censoring (no I/O, wasm-safe).

pub mod geom;
pub mod pico;

pub use geom::FaceBox;
pub use pico::{DetectParams, PicoDetector};

/// Crate version, for `--version` strings and the web UI footer.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
