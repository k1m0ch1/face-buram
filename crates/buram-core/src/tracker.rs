//! Temporal face tracker for video.
//!
//! A face that is missed for even one frame is a privacy leak, and PICO misses frames
//! (RESEARCH.md §2.2). The tracker therefore:
//!
//! * associates detections across frames (centre distance / IoU against a velocity-predicted box),
//! * **interpolates** gaps up to `max_gap` frames,
//! * **holds** boxes `hold_before` frames before a track's first detection and `hold_after`
//!   frames after its last one,
//! * rejects **size outliers** (a sudden 2× box is an eye/mouth/background false hit),
//! * drops one-off false positives (`min_hits`) unless the single hit is very confident.
//!
//! Two ways to use it, both memory-light (only boxes are stored, never pixels):
//!
//! 1. *Two-pass* (best): `push` every frame's detections, then [`Tracker::finish`] gives a
//!    [`Plan`] with interpolation and look-behind/look-ahead. Pass 2 decodes again and censors.
//! 2. *Causal* (single pass): the boxes returned by [`Tracker::push`] already include hold-after
//!    and velocity prediction for tracks that just vanished.

use crate::geom::FaceBox;

#[derive(Clone, Debug)]
pub struct TrackerConfig {
    /// Max consecutive missed frames bridged by interpolation / keeping a track alive.
    pub max_gap: u32,
    /// Frames to cover *before* a track's first detection.
    pub hold_before: u32,
    /// Frames to cover *after* a track's last detection.
    pub hold_after: u32,
    /// Observations needed for a track to be censored...
    pub min_hits: u32,
    /// ...unless one observation has at least this score.
    pub strong_score: f32,
    /// Max ratio between a detection's size and the track's size to be associated.
    pub max_size_ratio: f32,
    /// Association accepts when `centre_distance / size` is below this, or IoU above `match_iou`.
    pub match_dist: f32,
    pub match_iou: f32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            max_gap: 30,
            hold_before: 8,
            hold_after: 15,
            min_hits: 2,
            strong_score: 25.0,
            max_size_ratio: 1.6,
            match_dist: 0.6,
            match_iou: 0.2,
        }
    }
}

#[derive(Clone, Debug)]
struct Track {
    obs: Vec<(u32, FaceBox)>,
    best_score: f32,
    /// Per-frame velocity of the centre (px/frame), damped.
    vx: f32,
    vy: f32,
}

impl Track {
    fn last(&self) -> (u32, FaceBox) {
        *self.obs.last().unwrap()
    }

    fn predict(&self, frame: u32) -> FaceBox {
        let (lf, b) = self.last();
        let dt = (frame - lf) as f32;
        FaceBox::new(b.x + self.vx * dt, b.y + self.vy * dt, b.w, b.h, b.score)
    }
}

pub struct Tracker {
    cfg: TrackerConfig,
    tracks: Vec<Track>,
    frame: u32,
}

/// Final per-frame boxes (CSR layout: no per-frame allocations).
#[derive(Clone, Debug, Default)]
pub struct Plan {
    offsets: Vec<u32>,
    boxes: Vec<FaceBox>,
}

impl Plan {
    pub fn frames(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Boxes to censor on frame `i` (empty slice past the end).
    pub fn frame(&self, i: usize) -> &[FaceBox] {
        if i + 1 >= self.offsets.len() {
            return &[];
        }
        &self.boxes[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    pub fn total_boxes(&self) -> usize {
        self.boxes.len()
    }
}

impl Tracker {
    pub fn new(cfg: TrackerConfig) -> Self {
        Self {
            cfg,
            tracks: Vec::new(),
            frame: 0,
        }
    }

    /// Number of frames pushed so far.
    pub fn frames(&self) -> u32 {
        self.frame
    }

    /// Feed one frame's detections. Returns the *causal* boxes for this frame:
    /// observed boxes plus predicted boxes for live tracks that were not detected now.
    pub fn push(&mut self, dets: &[FaceBox]) -> Vec<FaceBox> {
        let f = self.frame;
        self.frame += 1;
        let cfg = &self.cfg;

        // candidate pairs (cost, track, det)
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (ti, t) in self.tracks.iter().enumerate() {
            let (lf, last) = t.last();
            if f - lf > cfg.max_gap + 1 {
                continue;
            }
            let pred = t.predict(f);
            // tolerance grows slightly while a track is unseen
            let slack = 1.0 + 0.05 * (f - lf - 1) as f32;
            for (di, d) in dets.iter().enumerate() {
                let ratio = d.w / last.w.max(1e-3);
                if ratio > cfg.max_size_ratio || ratio < 1.0 / cfg.max_size_ratio {
                    continue;
                }
                let dist = ((d.cx() - pred.cx()).powi(2) + (d.cy() - pred.cy()).powi(2)).sqrt()
                    / pred.w.max(d.w).max(1e-3);
                let iou = pred.iou(d);
                if dist < cfg.match_dist * slack || iou > cfg.match_iou {
                    pairs.push((dist - iou, ti, di));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut t_used = vec![false; self.tracks.len()];
        let mut d_used = vec![false; dets.len()];
        for (_, ti, di) in pairs {
            if t_used[ti] || d_used[di] {
                continue;
            }
            t_used[ti] = true;
            d_used[di] = true;
            let t = &mut self.tracks[ti];
            let (lf, last) = t.last();
            let d = dets[di];
            let dt = (f - lf) as f32;
            // damped velocity estimate, clamped to half a box per frame
            let lim = d.w * 0.5;
            let nvx = ((d.cx() - last.cx()) / dt).clamp(-lim, lim);
            let nvy = ((d.cy() - last.cy()) / dt).clamp(-lim, lim);
            t.vx = 0.5 * t.vx + 0.5 * nvx;
            t.vy = 0.5 * t.vy + 0.5 * nvy;
            t.best_score = t.best_score.max(d.score);
            t.obs.push((f, d));
        }
        for (di, d) in dets.iter().enumerate() {
            if !d_used[di] {
                self.tracks.push(Track {
                    obs: vec![(f, *d)],
                    best_score: d.score,
                    vx: 0.0,
                    vy: 0.0,
                });
            }
        }

        // Causal output.
        let mut out = Vec::new();
        for t in &self.tracks {
            let (lf, last) = t.last();
            if lf == f {
                if self.confirmed(t, true) {
                    out.push(last);
                }
            } else if f - lf <= cfg.hold_after && f - lf <= cfg.max_gap && self.confirmed(t, false)
            {
                out.push(t.predict(f));
            }
        }
        out
    }

    /// `provisional`: on the current frame a first-time detection is censored immediately
    /// (cheap false positive vs. an unprotected face).
    fn confirmed(&self, t: &Track, provisional: bool) -> bool {
        provisional
            || t.obs.len() as u32 >= self.cfg.min_hits
            || t.best_score >= self.cfg.strong_score
    }

    /// Finish and build the full-hindsight plan (interpolation, hold before/after).
    pub fn finish(self) -> Plan {
        let n = self.frame;
        let cfg = &self.cfg;
        let mut items: Vec<(u32, FaceBox)> = Vec::new();
        for t in &self.tracks {
            if (t.obs.len() as u32) < cfg.min_hits && t.best_score < cfg.strong_score {
                continue;
            }
            let obs = reject_size_outliers(&t.obs, cfg.max_size_ratio);
            if obs.is_empty() {
                continue;
            }
            // before
            let (f0, b0) = obs[0];
            for f in f0.saturating_sub(cfg.hold_before)..f0 {
                items.push((f, b0));
            }
            for pair in obs.windows(2) {
                let ((fa, a), (fb, b)) = (pair[0], pair[1]);
                items.push((fa, a));
                let gap = fb - fa - 1;
                if gap == 0 {
                    continue;
                }
                if gap <= cfg.max_gap {
                    for f in fa + 1..fb {
                        let u = (f - fa) as f32 / (fb - fa) as f32;
                        items.push((f, lerp(&a, &b, u)));
                    }
                } else {
                    // too long to trust interpolation: hold both ends, leave the middle alone
                    for f in fa + 1..(fa + 1 + cfg.hold_after).min(fb) {
                        items.push((f, a));
                    }
                    for f in fb.saturating_sub(cfg.hold_before).max(fa + 1)..fb {
                        items.push((f, b));
                    }
                }
            }
            let (fl, bl) = *obs.last().unwrap();
            items.push((fl, bl));
            for f in fl + 1..(fl + 1 + cfg.hold_after).min(n) {
                items.push((f, bl));
            }
        }
        items.retain(|(f, _)| *f < n);
        items.sort_by_key(|(f, _)| *f);
        // CSR
        let mut offsets = Vec::with_capacity(n as usize + 1);
        let mut boxes = Vec::with_capacity(items.len());
        let mut it = items.into_iter().peekable();
        for f in 0..n {
            offsets.push(boxes.len() as u32);
            while let Some((_, b)) = it.next_if(|(fi, _)| *fi == f) {
                boxes.push(b);
            }
        }
        offsets.push(boxes.len() as u32);
        Plan { offsets, boxes }
    }
}

fn lerp(a: &FaceBox, b: &FaceBox, u: f32) -> FaceBox {
    // Union-ish: interpolate centre and take the larger size so the face stays covered.
    let w = a.w * (1.0 - u) + b.w * u;
    let h = a.h * (1.0 - u) + b.h * u;
    let cx = a.cx() * (1.0 - u) + b.cx() * u;
    let cy = a.cy() * (1.0 - u) + b.cy() * u;
    FaceBox::new(cx - w * 0.5, cy - h * 0.5, w, h, a.score.min(b.score))
}

/// Drop observations whose size deviates from the track's median size by more than `ratio`.
fn reject_size_outliers(obs: &[(u32, FaceBox)], ratio: f32) -> Vec<(u32, FaceBox)> {
    if obs.len() < 3 {
        return obs.to_vec();
    }
    let mut ws: Vec<f32> = obs.iter().map(|(_, b)| b.w).collect();
    ws.sort_by(|a, b| a.total_cmp(b));
    let med = ws[ws.len() / 2];
    let kept: Vec<_> = obs
        .iter()
        .copied()
        .filter(|(_, b)| b.w <= med * ratio && b.w >= med / ratio)
        .collect();
    if kept.is_empty() {
        obs.to_vec()
    } else {
        kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fb(x: f32, y: f32, s: f32, score: f32) -> FaceBox {
        FaceBox::new(x, y, s, s, score)
    }

    fn cfg() -> TrackerConfig {
        TrackerConfig {
            max_gap: 10,
            hold_before: 3,
            hold_after: 4,
            min_hits: 2,
            strong_score: 50.0,
            ..Default::default()
        }
    }

    /// `frames[i]` = detections on frame i.
    fn plan(frames: &[Vec<FaceBox>]) -> Plan {
        let mut t = Tracker::new(cfg());
        for f in frames {
            t.push(f);
        }
        t.finish()
    }

    #[test]
    fn interpolates_missed_frames_and_holds_ends() {
        // detected on frames 5,6, (miss 7,8,9), 10,11 — moving right 2px/frame
        let mut frames = vec![vec![]; 20];
        for f in [5u32, 6, 10, 11] {
            frames[f as usize] = vec![fb(100.0 + 2.0 * f as f32, 50.0, 40.0, 10.0)];
        }
        let p = plan(&frames);
        assert_eq!(p.frames(), 20);
        for f in 2..=15 {
            assert_eq!(p.frame(f).len(), 1, "frame {f} should be covered");
        }
        assert!(p.frame(1).is_empty() && p.frame(16).is_empty());
        // interpolated frame 8 ≈ x=116
        let b = p.frame(8)[0];
        assert!((b.x - 116.0).abs() < 0.5, "{b:?}");
        // hold-before uses first observation, hold-after the last
        assert_eq!(p.frame(2)[0].x, 110.0);
        assert_eq!(p.frame(15)[0].x, 122.0);
    }

    #[test]
    fn single_false_positive_is_dropped_offline_but_censored_causally() {
        let mut frames = vec![vec![]; 10];
        frames[4] = vec![fb(10.0, 10.0, 30.0, 8.0)];
        let mut t = Tracker::new(cfg());
        let causal: Vec<_> = frames.iter().map(|f| t.push(f)).collect();
        assert_eq!(
            causal[4].len(),
            1,
            "never leave a fresh detection uncovered"
        );
        assert!(t.finish().total_boxes() == 0);
    }

    #[test]
    fn strong_single_detection_is_kept() {
        let mut frames = vec![vec![]; 10];
        frames[4] = vec![fb(10.0, 10.0, 30.0, 99.0)];
        let p = plan(&frames);
        assert!(!p.frame(4).is_empty() && !p.frame(2).is_empty() && !p.frame(7).is_empty());
    }

    #[test]
    fn size_outlier_rejected() {
        let mut frames = vec![vec![]; 8];
        for fr in frames.iter_mut() {
            *fr = vec![fb(100.0, 100.0, 40.0, 10.0)];
        }
        // frame 3 has a bogus 2.5× box at the same place → must not join the track / inflate it
        frames[3] = vec![fb(100.0, 100.0, 40.0, 10.0), fb(80.0, 80.0, 100.0, 10.0)];
        let p = plan(&frames);
        for f in 0..8 {
            assert!(p.frame(f).iter().all(|b| b.w < 60.0 || f == 3), "frame {f}");
        }
        // frame 3 bogus box is a one-hit track → dropped
        assert_eq!(p.frame(3).len(), 1);
        assert!(p.frame(3)[0].w < 60.0);
    }

    #[test]
    fn two_faces_stay_separate() {
        let mut frames = vec![vec![]; 12];
        for (f, fr) in frames.iter_mut().enumerate() {
            *fr = vec![
                fb(20.0 + f as f32, 20.0, 30.0, 10.0),
                fb(300.0 - f as f32, 200.0, 36.0, 10.0),
            ];
        }
        frames[6] = vec![frames[6][1]]; // first face missed once
        let p = plan(&frames);
        for f in 0..12 {
            assert_eq!(p.frame(f).len(), 2, "frame {f}");
        }
    }

    #[test]
    fn long_gap_is_not_bridged_but_ends_are_held() {
        let mut frames = vec![vec![]; 60];
        for f in [2usize, 3, 50, 51] {
            frames[f] = vec![fb(10.0, 10.0, 30.0, 10.0)];
        }
        let p = plan(&frames);
        assert_eq!(p.frame(3 + 4).len(), 1); // hold after
        assert!(p.frame(25).is_empty()); // middle uncovered
        assert_eq!(p.frame(48).len(), 1); // hold before 2nd appearance
    }

    #[test]
    fn causal_push_holds_after_loss() {
        let mut t = Tracker::new(cfg());
        let mut out = vec![];
        for f in 0..12u32 {
            let d = if f < 4 {
                vec![fb(10.0 + 3.0 * f as f32, 10.0, 30.0, 10.0)]
            } else {
                vec![]
            };
            out.push(t.push(&d));
        }
        assert_eq!(out[3].len(), 1);
        for (f, o) in out.iter().enumerate().take(8).skip(4) {
            assert_eq!(o.len(), 1, "frame {f}"); // hold_after = 4
        }
        assert!(out[8].is_empty());
        // predicted ahead using velocity (3px/frame)
        assert!(out[5][0].x > out[3][0].x + 3.0);
    }

    #[test]
    fn plan_out_of_range_is_empty() {
        let p = Plan::default();
        assert!(p.frame(5).is_empty());
    }
}
