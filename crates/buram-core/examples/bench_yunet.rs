//! Dev tool: time YuNet per input size. usage: bench_yunet <yunet.onnx>
use buram_core::YuNet;
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut y = YuNet::load(&std::fs::read(&a[1]).unwrap()).unwrap();
    let (w, h) = (886u32, 1920u32);
    let img: Vec<u8> = (0..(w * h * 4) as usize)
        .map(|i| ((i * 31 + i / 7) % 251) as u8)
        .collect();
    for side in [480u32, 960, 1920] {
        y.params.input_side = side;
        y.detect_rgba(&img, w, h).unwrap();
        let t = Instant::now();
        for _ in 0..3 {
            y.detect_rgba(&img, w, h).unwrap();
        }
        println!(
            "side {side}: {:.0} ms",
            t.elapsed().as_secs_f64() * 1000.0 / 3.0
        );
    }
}
