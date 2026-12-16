//! Single-scale YuNet on the committed fixture (needs the `embedded-yunet` feature, which the CLI
//! enables, so `cargo test` at the workspace root runs it).
#![cfg(feature = "embedded-yunet")]
use buram_core::YuNet;

#[test]
fn yunet_finds_the_face_and_nothing_on_flat() {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/astronaut.png");
    let img = image::open(p).expect("fixture").to_rgba8();
    let (w, h) = img.dimensions();
    let mut y = YuNet::load(buram_core::yunet::embedded_model()).expect("load");
    let faces = y.detect_rgba(img.as_raw(), w, h).unwrap();
    eprintln!("yunet: {faces:?}");
    assert!(
        faces
            .iter()
            .any(|f| f.cx() > 170.0 && f.cx() < 260.0 && f.cy() > 30.0 && f.cy() < 130.0),
        "{faces:?}"
    );
    assert!(y
        .detect_rgba(&vec![128u8; 256 * 256 * 4], 256, 256)
        .unwrap()
        .is_empty());
}
