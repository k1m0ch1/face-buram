//! Dev tool: dump raw per-scale detections of a video (via ffmpeg pipe) as JSON, so that tracker
//! and post-processing can be tuned offline (`bench/tune.py`). Not shipped.
//! usage: dump_dets <video> <yunet.onnx> <out.json> <w> <h> [sides=480,960,1920] [stride=1]
use buram_core::{PicoDetector, YuNet};
use std::io::{Read, Write};
use std::process::{Command, Stdio};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (video, model, out) = (&a[1], &a[2], &a[3]);
    let (w, h): (usize, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let sides: Vec<u32> = a
        .get(6)
        .map(|s| s.as_str())
        .unwrap_or("480,960,1920")
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let model = std::fs::read(model).unwrap();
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
    let mut all: Vec<String> = Vec::new();
    let mut idx = 0usize;
    let mut dets: Vec<(YuNet, PicoDetector)> = (0..threads)
        .map(|_| {
            let mut y = YuNet::load(&model).unwrap();
            y.params.score = 0.3;
            y.params.min_face = 12.0;
            (y, PicoDetector::new())
        })
        .collect();
    loop {
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        while bufs.len() < threads {
            let mut b = vec![0u8; fsz];
            let mut n = 0;
            while n < fsz {
                let k = so.read(&mut b[n..]).unwrap();
                if k == 0 {
                    break;
                }
                n += k;
            }
            if n < fsz {
                break;
            }
            bufs.push(b);
        }
        if bufs.is_empty() {
            break;
        }
        let mut res: Vec<String> = vec![String::new(); bufs.len()];
        std::thread::scope(|s| {
            for ((r, b), d) in res.iter_mut().zip(&bufs).zip(dets.iter_mut()) {
                let sides = &sides;
                s.spawn(move || {
                    let mut parts = Vec::new();
                    for &sd in sides {
                        d.0.params.input_side = sd;
                        let v = d.0.detect_rgba(b, w as u32, h as u32).unwrap();
                        let js: Vec<String> = v
                            .iter()
                            .map(|f| {
                                format!(
                                    "[{:.1},{:.1},{:.1},{:.1},{:.1}]",
                                    f.x, f.y, f.w, f.h, f.score
                                )
                            })
                            .collect();
                        parts.push(format!("\"y{sd}\":[{}]", js.join(",")));
                    }
                    let v = d.1.detect_rgba(b, w as u32, h as u32);
                    let js: Vec<String> = v
                        .iter()
                        .map(|f| {
                            format!(
                                "[{:.1},{:.1},{:.1},{:.1},{:.1}]",
                                f.x, f.y, f.w, f.h, f.score
                            )
                        })
                        .collect();
                    parts.push(format!("\"pico\":[{}]", js.join(",")));
                    *r = format!("{{{}}}", parts.join(","));
                });
            }
        });
        idx += res.len();
        all.extend(res);
        eprintln!("{idx}");
    }
    let mut f = std::fs::File::create(out).unwrap();
    write!(f, "[{}]", all.join(",\n")).unwrap();
    let _ = ch.wait();
}
