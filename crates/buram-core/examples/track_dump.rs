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
    let mut cfg = TrackerConfig::accurate(fps, stride, w.min(h));
    // dev knobs: TUNE="strong_agree=2,strong_multi_score=70,loose_score=999,..."
    for kv in std::env::var("TUNE").unwrap_or_default().split(',') {
        if let Some((k, v)) = kv.split_once('=') {
            let f: f32 = v.parse().unwrap();
            match k {
                "strong_agree" => cfg.strong_agree = f as u8,
                "strong_multi_score" => cfg.strong_multi_score = f,
                "loose_agree_score" => cfg.loose_agree_score = f,
                "loose_score" => cfg.loose_score = f,
                "small_frac" => cfg.small_frac = f,
                "small_la" => cfg.small_loose_agree_score = f,
                "small_ls" => cfg.small_loose_score = f,
                "large_frac" => cfg.large_frac = f,
                "scene_big_frac" => cfg.scene_big_frac = f,
                "grow_rate" => cfg.grow_rate = f,
                "grow_cap" => cfg.grow_cap = f,
                "big_frac" => cfg.big_frac = f,
                "vel_min" => cfg.vel_min = f,
                "vel_cap" => cfg.vel_cap = f,
                "weak_grow_cap" => cfg.weak_grow_cap = f,
                "grow_max_frac" => cfg.grow_max_frac = f,
                "min_agree_frac" => cfg.min_agree_frac = f,
                "agree_free_strong" => cfg.agree_free_strong = f as u32,
                "large_strong_hits" => cfg.large_strong_hits = f as u32,
                "large_strong_frac" => cfg.large_strong_frac = f,
                "weak_agree_frac" => cfg.weak_agree_frac = f,
                "weak_max_score" => cfg.weak_max_score = f,
                "big_score" => cfg.big_score = f,
                "big_hits" => cfg.big_hits = f as u32,
                "link_min_len" => cfg.link_min_len = f as u32,
                "link_dt" => cfg.link_dt = f as u32,
                "link_dist" => cfg.link_dist = f,
                "loose_hits" => cfg.loose_hits = f as u32,
                "scene_min_frames" => cfg.scene_min_frames = f as u32,
                "max_gap" => cfg.max_gap = f as u32,
                "hold" => {
                    cfg.hold_before = f as u32;
                    cfg.hold_after = f as u32
                }
                _ => panic!("unknown knob {k}"),
            }
        }
    }
    let mut t = Tracker::new(cfg);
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
    if let Some(path) = a.get(6) {
        let mut o = String::from("[");
        let acc = t.accepted_flags();
        for (i, (sc, obs)) in t.raw_tracks().iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            let v: Vec<String> = obs
                .iter()
                .map(|(f, b)| {
                    format!(
                        "[{f},{:.1},{:.1},{:.1},{:.1},{:.1},{}]",
                        b.x, b.y, b.w, b.h, b.score, b.agree
                    )
                })
                .collect();
            o.push_str(&format!("[{sc},[{}],{}]", v.join(","), acc[i] as u8));
        }
        o.push(']');
        std::fs::write(path, o).unwrap();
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
