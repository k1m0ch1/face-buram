//! Real-photo detector test. The fixture (`tests/data/lena.png`, from pico-detect's assets) is
//! deliberately NOT committed; the test skips when it is absent.
use buram_core::PicoDetector;

fn load(path: &str) -> Option<(Vec<u8>, u32, u32)> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    let img = image::open(p).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    Some((img.into_raw(), w, h))
}

#[test]
fn finds_the_face_in_portrait() {
    let Some((rgba, w, h)) = load("tests/data/lena.png") else {
        eprintln!("fixture missing, skipping");
        return;
    };
    let mut d = PicoDetector::new();
    let faces = d.detect_rgba(&rgba, w, h);
    eprintln!("{faces:?}");
    assert!(!faces.is_empty(), "no face found");
    let f = faces
        .iter()
        .max_by(|a, b| a.score.total_cmp(&b.score))
        .unwrap();
    // face is roughly x 215..355, y 200..385
    assert!(
        f.cx() > 230.0 && f.cx() < 340.0 && f.cy() > 220.0 && f.cy() < 370.0,
        "{f:?}"
    );
    assert!(f.w > 90.0 && f.w < 260.0, "{f:?}");
}
