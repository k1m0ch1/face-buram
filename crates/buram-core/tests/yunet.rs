//! Runs the real YuNet model if present (downloaded, not committed): `tmp/yunet/yunet.onnx` or `web/public/models/yunet.onnx`.
use buram_core::{PicoDetector, YuNet};

fn model() -> Option<Vec<u8>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    ["web/public/models/yunet.onnx", "tmp/yunet/yunet.onnx"]
        .iter()
        .find_map(|p| std::fs::read(root.join(p)).ok())
}

#[test]
fn yunet_finds_the_face_and_beats_nothing_on_flat() {
    let (Some(bytes), Ok(img)) = (
        model(),
        image::open(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lena.png")),
    ) else {
        eprintln!("model or fixture missing, skipping");
        return;
    };
    let img = img.to_rgba8();
    let (w, h) = img.dimensions();
    let mut y = YuNet::load(&bytes).expect("load");
    let faces = y.detect_rgba(img.as_raw(), w, h).unwrap();
    eprintln!("yunet: {faces:?}");
    assert!(!faces.is_empty());
    let f = &faces[0];
    assert!(
        f.cx() > 230.0 && f.cx() < 340.0 && f.cy() > 230.0 && f.cy() < 370.0,
        "{f:?}"
    );
    assert!(y
        .detect_rgba(&vec![128u8; 256 * 256 * 4], 256, 256)
        .unwrap()
        .is_empty());
    let _ = PicoDetector::new();
}
