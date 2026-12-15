use crate::{Args, Setup};
use anyhow::{bail, Context, Result};
use buram_core::PicoDetector;
use image::{codecs::jpeg::JpegEncoder, DynamicImage, ImageDecoder, ImageReader};
use std::{fs::File, io::BufWriter, path::Path};

pub fn run(args: &Args, setup: &Setup, out: &Path) -> Result<()> {
    let mut decoder = ImageReader::open(args.input())
        .with_context(|| format!("open {}", args.input().display()))?
        .with_guessed_format()?
        .into_decoder()
        .context("decode image")?;
    // EXIF is dropped on output, so bake the orientation into the pixels first.
    let orientation = decoder.orientation()?;
    let mut img = DynamicImage::from_decoder(decoder)?;
    img.apply_orientation(orientation);
    let (w, h) = (img.width(), img.height());
    let mut rgba = img.into_rgba8().into_raw();

    let mut det = PicoDetector::with_params(setup.detect.clone());
    let faces = det.detect_rgba(&rgba, w, h);
    if args.list() {
        for f in &faces {
            println!(
                "{{\"x\":{:.0},\"y\":{:.0},\"w\":{:.0},\"h\":{:.0},\"score\":{:.1}}}",
                f.x, f.y, f.w, f.h, f.score
            );
        }
        return Ok(());
    }
    setup
        .censor()
        .censor(&mut rgba, w, h, &faces, &setup.censor)?;

    // Re-encode from raw pixels: no EXIF / XMP / ICC / embedded thumbnail survives.
    let ext = out
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("png")
        .to_ascii_lowercase();
    let buf = image::RgbaImage::from_raw(w, h, rgba).context("buffer size")?;
    match ext.as_str() {
        "jpg" | "jpeg" => {
            let rgb = DynamicImage::ImageRgba8(buf).into_rgb8();
            let f = BufWriter::new(File::create(out)?);
            JpegEncoder::new_with_quality(f, 92).encode_image(&rgb)?;
        }
        "png" | "webp" | "bmp" | "gif" => DynamicImage::ImageRgba8(buf).save(out)?,
        e => bail!("unsupported output extension '.{e}'"),
    }
    if !args.quiet() {
        eprintln!(
            "{} face(s) censored ({}) → {}",
            faces.len(),
            setup.censor.mode.name(),
            out.display()
        );
    }
    Ok(())
}
