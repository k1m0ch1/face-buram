//! Dev tool: run `Tracker` (accurate config) over a `dump_multi` JSON and print the plan as JSON
//! `[[ [x,y,w,h], ...] per frame]`. usage: track_dump <dump.json> <fps> <w> <h> [stride]
use buram_core::{FaceBox, Tracker, TrackerConfig};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).unwrap();
    let v: serde_like::Dump = serde_like::parse(&text);
    let fps: f32 = a[2].parse().unwrap();
    let (w, h): (u32, u32) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let stride: u32 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(1);
    let mut t = Tracker::new(TrackerConfig::accurate(fps, stride, w.min(h)));
    for (i, f) in v.frames.iter().enumerate() {
        if v.cuts.contains(&i) {
            t.mark_cut();
        }
        let dets: Vec<FaceBox> = if i as u32 % stride == 0 {
            f.clone()
        } else {
            vec![]
        };
        t.push(&dets);
    }
    let p = t.finish();
    let mut out = String::from("[");
    for i in 0..p.frames() {
        if i > 0 {
            out.push(',');
        }
        let b: Vec<String> = p
            .frame(i)
            .iter()
            .map(|b| {
                format!(
                    "[{:.1},{:.1},{:.1},{:.1},{:.1}]",
                    b.x, b.y, b.w, b.h, b.score
                )
            })
            .collect();
        out.push_str(&format!("[{}]", b.join(",")));
    }
    out.push(']');
    println!("{out}");
}

/// Minimal parser for the fixed dump format (avoids a serde dependency).
mod serde_like {
    use buram_core::FaceBox;
    pub struct Dump {
        pub cuts: Vec<usize>,
        pub frames: Vec<Vec<FaceBox>>,
    }
    pub fn parse(s: &str) -> Dump {
        let ci = s.find("\"cuts\":[").unwrap() + 8;
        let ce = ci + s[ci..].find(']').unwrap();
        let cuts = s[ci..ce]
            .split(',')
            .filter(|x| !x.trim().is_empty())
            .map(|x| x.trim().parse().unwrap())
            .collect();
        let fi = s.find("\"frames\":[").unwrap() + 10;
        let body = &s[fi..s.len() - 2];
        let mut frames = Vec::new();
        let mut cur: Vec<FaceBox> = Vec::new();
        let mut depth = 0;
        let mut tok = String::new();
        for c in body.chars() {
            match c {
                '[' => {
                    depth += 1;
                    tok.clear();
                    if depth == 1 {
                        cur = Vec::new();
                    }
                }
                ']' => {
                    if depth == 2 {
                        let n: Vec<f32> =
                            tok.split(',').map(|x| x.trim().parse().unwrap()).collect();
                        cur.push(FaceBox::new(n[0], n[1], n[2], n[3], n[4]).with_agree(n[5] as u8));
                    } else if depth == 1 {
                        frames.push(std::mem::take(&mut cur));
                    }
                    depth -= 1;
                    tok.clear();
                }
                ',' if depth < 2 => {}
                '\n' => {}
                _ => tok.push(c),
            }
        }
        Dump { cuts, frames }
    }
}
