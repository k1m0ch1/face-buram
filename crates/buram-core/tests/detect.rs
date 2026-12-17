//! Real-photo detector tests on a committed public-domain fixture: `tests/fixtures/astronaut.png`
//! (NASA portrait of Eileen Collins, via scikit-image's `data.astronaut()`; US-government work,
//! public domain). Face is at roughly x 175..250, y 30..115.
use buram_core::PicoDetector;

fn load(path: &str) -> (Vec<u8>, u32, u32) {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    let img = image::open(p)
        .expect("fixture must be committed")
        .to_rgba8();
    let (w, h) = img.dimensions();
    (img.into_raw(), w, h)
}

#[test]
fn pico_finds_the_face_in_portrait() {
    let (rgba, w, h) = load("tests/fixtures/astronaut.png");
    let mut d = PicoDetector::new();
    let faces = d.detect_rgba(&rgba, w, h);
    eprintln!("{faces:?}");
    assert!(!faces.is_empty(), "no face found");
    let f = faces
        .iter()
        .max_by(|a, b| a.score.total_cmp(&b.score))
        .unwrap();
    assert!(
        f.cx() > 170.0 && f.cx() < 260.0 && f.cy() > 30.0 && f.cy() < 130.0,
        "{f:?}"
    );
}

#[cfg(feature = "embedded-yunet")]
#[test]
fn accurate_yunet_finds_the_face_and_nothing_on_flat() {
    use buram_core::MultiYuNet;
    let (rgba, w, h) = load("tests/fixtures/astronaut.png");
    let mut m = MultiYuNet::load(buram_core::yunet::embedded_model()).unwrap();
    let faces = MultiYuNet::filter_still(m.detect_rgba(&rgba, w, h).unwrap(), w, h);
    eprintln!("{faces:?}");
    assert!(
        faces
            .iter()
            .any(|f| f.cx() > 170.0 && f.cx() < 260.0 && f.cy() > 30.0 && f.cy() < 130.0),
        "face not found: {faces:?}"
    );
    let flat = m
        .detect_rgba(&vec![128u8; 256 * 256 * 4], 256, 256)
        .unwrap();
    assert!(flat.is_empty());
}

/// F1-01: on frames smaller than the larger scales, the face must still reach the agreement
/// (`agree >= 2`) the tracker demands for a strong hit.
#[cfg(feature = "embedded-yunet")]
#[test]
fn small_frames_still_reach_full_agreement() {
    use buram_core::MultiYuNet;
    let (rgba, w, h) = load("tests/fixtures/astronaut.png");
    assert!(w.max(h) <= 640, "fixture is meant to be a small frame");
    let mut m = MultiYuNet::load(buram_core::yunet::embedded_model()).unwrap();
    let faces = m.detect_rgba(&rgba, w, h).unwrap();
    let best = faces
        .iter()
        .find(|f| f.cx() > 170.0 && f.cx() < 260.0 && f.cy() > 30.0 && f.cy() < 130.0)
        .expect("face found");
    assert!(best.agree >= 2, "agree = {} on a small frame", best.agree);
}
