//! Dev tool: run the production `MultiYuNet` once over a video and cache boxes (with cross-scale
//! agreement) and scene cuts as JSON, so the tracker can be tuned in seconds with `track_dump`.
//! usage: dump_multi <video> <out.json> <w> <h>
use buram_core::{MultiYuNet, SceneCutDetector};
use std::io::{Read, Write};
use std::process::{Command, Stdio};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (video, out) = (&a[1], &a[2]);
    let (w, h): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let model = buram_core::yunet::embedded_model();
    let threads = 12usize;
    let mut ch = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i", video])
        .args([
            "-an",
            "-fps_mode",
            "passthrough",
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
    let fsz = w * h * 4;
    let scales: Option<Vec<u32>> = std::env::var("SCALES")
        .ok()
        .map(|s| s.split(',').map(|v| v.parse().unwrap()).collect());
    let alt: usize = std::env::var("HI_STRIDE")
        .ok()
        .map(|v| v.parse().unwrap())
        .unwrap_or(1);
    let mut dets: Vec<MultiYuNet> = (0..threads)
        .map(|_| {
            let mut m = MultiYuNet::load(model).unwrap();
            if let Some(s) = &scales {
                m.scales = s.clone();
            }
            m
        })
        .collect();
    let mut cuts = SceneCutDetector::default();
    let (mut frames, mut cutlist, mut idx) = (Vec::<String>::new(), Vec::<usize>::new(), 0usize);
    loop {
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        while bufs.len() < threads {
            let mut b = vec![0u8; fsz];
            if so.read_exact(&mut b).is_err() {
                break;
            }
            bufs.push(b);
        }
        if bufs.is_empty() {
            break;
        }
        for (i, b) in bufs.iter().enumerate() {
            // cut detection on a downscaled copy would be cheaper; full frame sampling is cheap enough
            if cuts.push_rgba(b, w as u32, h as u32) {
                cutlist.push(idx + i);
            }
        }
        let mut res = vec![String::new(); bufs.len()];
        std::thread::scope(|s| {
            for (i, ((r, b), d)) in res.iter_mut().zip(&bufs).zip(dets.iter_mut()).enumerate() {
                let full = (idx + i) % alt == 0;
                s.spawn(move || {
                    let v = d.detect_rgba_opt(b, w as u32, h as u32, full).unwrap();
                    let js: Vec<String> = v
                        .iter()
                        .map(|f| {
                            format!(
                                "[{:.1},{:.1},{:.1},{:.1},{:.1},{}]",
                                f.x, f.y, f.w, f.h, f.score, f.agree
                            )
                        })
                        .collect();
                    *r = format!("[{}]", js.join(","));
                });
            }
        });
        idx += res.len();
        frames.extend(res);
        eprintln!("{idx}");
    }
    let _ = ch.wait();
    let mut f = std::fs::File::create(out).unwrap();
    write!(
        f,
        "{{\"cuts\":{cutlist:?},\"frames\":[{}]}}",
        frames.join(",\n")
    )
    .unwrap();
}
