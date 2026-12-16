//! Dev tool: print scene cuts (frame indices) of a video. usage: cuts <video> [threshold]
use buram_core::SceneCutDetector;
use std::io::Read;
use std::process::{Command, Stdio};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (w, h) = (192usize, 416usize);
    let mut ch = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-i",
            &a[1],
            "-an",
            "-fps_mode",
            "passthrough",
        ])
        .args([
            "-vf",
            &format!("scale={w}:{h}:flags=area"),
            "-pix_fmt",
            "rgba",
            "-f",
            "rawvideo",
            "-",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut so = ch.stdout.take().unwrap();
    let mut d = SceneCutDetector::new(a.get(2).map(|s| s.parse().unwrap()).unwrap_or(0.35));
    let mut buf = vec![0u8; w * h * 4];
    let mut i = 0;
    let mut cuts = vec![];
    while so.read_exact(&mut buf).is_ok() {
        if d.push_rgba(&buf, w as u32, h as u32) {
            cuts.push(i);
        }
        i += 1;
    }
    let _ = ch.wait();
    println!("{cuts:?}");
}
