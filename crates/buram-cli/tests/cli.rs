use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_buram"))
}

fn tmp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("buram-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

/// Synthetic image (no real person): gradient + noise-free pattern.
fn make_image(p: &std::path::Path) {
    let img = image::RgbImage::from_fn(160, 120, |x, y| {
        image::Rgb([(x * 2) as u8, (y * 2) as u8, 128])
    });
    img.save(p).unwrap();
}

#[test]
fn insecure_mode_refused_without_flag() {
    let input = tmp("a.png");
    make_image(&input);
    let out = bin()
        .arg(&input)
        .args(["-m", "blur", "-o"])
        .arg(tmp("a.out.png"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("REVERSIBLE"));
}

#[test]
fn unknown_mode_and_missing_input_fail() {
    let input = tmp("b.png");
    make_image(&input);
    assert!(!bin()
        .arg(&input)
        .args(["-m", "wat"])
        .output()
        .unwrap()
        .status
        .success());
    assert!(!bin()
        .arg(tmp("nope.png"))
        .output()
        .unwrap()
        .status
        .success());
}

#[test]
fn image_roundtrip_strips_exif_and_refuses_overwrite() {
    let input = tmp("c.jpg");
    // JPEG with an EXIF APP1 segment carrying a marker string.
    let img = image::RgbImage::from_fn(64, 64, |x, y| image::Rgb([x as u8 * 3, y as u8 * 3, 100]));
    let mut jpg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new(&mut jpg)
        .encode_image(&img)
        .unwrap();
    let marker = b"Exif\0\0SECRET-GPS-MARKER";
    let mut with_exif = vec![0xFF, 0xD8, 0xFF, 0xE1];
    with_exif.extend_from_slice(&((marker.len() + 2) as u16).to_be_bytes());
    with_exif.extend_from_slice(marker);
    with_exif.extend_from_slice(&jpg[2..]);
    std::fs::write(&input, &with_exif).unwrap();
    assert!(with_exif.windows(10).any(|w| w == b"SECRET-GPS"));

    let out = tmp("c.out.jpg");
    let _ = std::fs::remove_file(&out);
    let r = bin()
        .arg(&input)
        .arg("-o")
        .arg(&out)
        .arg("-q")
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let bytes = std::fs::read(&out).unwrap();
    assert!(
        !bytes.windows(10).any(|w| w == b"SECRET-GPS"),
        "metadata leaked"
    );
    // second run without -y must refuse
    assert!(!bin()
        .arg(&input)
        .arg("-o")
        .arg(&out)
        .output()
        .unwrap()
        .status
        .success());
}
