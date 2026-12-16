//! Dev tool: multi-thread scaling of YuNet. usage: bench_mt <yunet.onnx> <side> <threads>
use buram_core::YuNet;
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    let side: u32 = a[2].parse().unwrap();
    let th: usize = a[3].parse().unwrap();
    let (w, h) = (
        886u32,
        a.get(4).map(|v| v.parse().unwrap()).unwrap_or(1920u32),
    );
    let img: Vec<u8> = (0..(w * h * 4) as usize)
        .map(|i| ((i * 31 + i / 7) % 251) as u8)
        .collect();
    let t = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..th {
            s.spawn(|| {
                let mut y = YuNet::load(&bytes).unwrap();
                y.params.input_side = side;
                y.detect_rgba(&img, w, h).unwrap();
                for _ in 0..6 {
                    y.detect_rgba(&img, w, h).unwrap();
                }
            });
        }
    });
    println!(
        "side {side} threads {th}: {:.0} ms per frame (wall/total frames)",
        t.elapsed().as_secs_f64() * 1000.0 / (7 * th) as f64
    );
}
