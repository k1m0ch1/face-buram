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
    /// Multi-scale mode (accurate detector): accept tracks by cross-scale agreement and by
    /// whether their *scene* really contains faces (see [`Tracker::finish`]).
    pub scene_gate: bool,
    /// A detection is "strong" when `agree >= strong_agree` and `score >= strong_multi_score`.
    pub strong_agree: u8,
    pub strong_multi_score: f32,
    /// In a face scene a non-strong track is kept if it has a hit with `agree >= 1` and at least
    /// this score (another scale confirms it)...
    pub loose_agree_score: f32,
    /// ...or any single hit with at least this score.
    pub loose_score: f32,
    /// Faces narrower than this fraction of `frame_min_dim` use the (more lenient) `small_*`
    /// loose thresholds: a small false box costs almost nothing, a missed small face is a leak.
    pub small_frac: f32,
    pub small_loose_agree_score: f32,
    pub small_loose_score: f32,
    /// Number of loose hits (see above) a non-strong track needs in a face scene.
    pub loose_hits: u32,
    /// A scene needs this many frames with a strong detection to count as a "face scene".
    pub scene_min_frames: u32,
    /// Shorter frame side in px; 0 disables the size rule below.
    pub frame_min_dim: f32,
    /// Boxes wider than this fraction of `frame_min_dim` are almost never faces (walls, food, floors).
    pub big_frac: f32,
    /// Tracks whose median width exceeds this fraction of `frame_min_dim` need a *strong* hit
    /// (cross-scale agreement + high score): a big single-scale box is a pan/floor/pot, not a face.
    pub large_frac: f32,
    /// Detections wider than this fraction of `frame_min_dim` do not make their scene a "face scene".
    pub scene_big_frac: f32,
    /// While a box is only held or interpolated (no detection) it grows by this fraction of its
    /// size per frame of distance to the nearest real detection (head motion between detections
    /// moves the face out of a static box), up to `grow_cap`.
    pub grow_rate: f32,
    pub grow_cap: f32,
    /// Held boxes drift along the track's recent velocity (estimated from its last `vel_span`
    /// detections) when it moves faster than `vel_min` box-widths per frame; drift is capped at
    /// `vel_cap` box-widths per frame. A running child out-paces a static hold.
    pub vel_min: f32,
    pub vel_cap: f32,
    pub vel_span: usize,
    /// Growth cap for tracks that never had a strong hit (they are the likeliest false positives,
    /// so their held boxes must not balloon).
    pub weak_grow_cap: f32,
    /// Grown boxes never get wider than this fraction of `frame_min_dim` (unless already wider).
    pub grow_max_frac: f32,
    /// Gated mode: a track needs at least this fraction of its detections confirmed by another
    /// scale (`agree >= 1`), unless it has `agree_free_strong` strong hits. Real faces fire at
    /// several scales; floors, pans and sockets mostly fire at one. 0 disables.
    pub min_agree_frac: f32,
    pub agree_free_strong: u32,
    /// Large tracks (median width > `large_frac`) need this many strong hits (not just one).
    pub large_strong_hits: u32,
    /// Large tracks with at least 5 detections need this fraction of them strong: a real big
    /// face is confirmed by several scales on most frames, a floor/wall box only now and then.
    pub large_strong_frac: f32,
    /// Track with no strong hit, fewer than `weak_agree_frac` of its hits confirmed by another
    /// scale and a best score below `weak_max_score` is rejected (0 disables).
    pub weak_agree_frac: f32,
    pub weak_max_score: f32,
    /// A track wider than `big_frac` needs `big_hits` detections with `agree >= strong_agree`
    /// and a score of at least `big_score`.
    pub big_score: f32,
    pub big_hits: u32,
    /// Non-strong tracks with at least `link_min_len` detections must start or end next to a
    /// strong track of the same scene (within `link_dt` frames and `link_dist` face widths):
    /// real faces are continuations of confidently seen faces, clutter usually floats alone.
    pub link_min_len: u32,
    pub link_dt: u32,
    pub link_dist: f32,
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
            scene_gate: false,
            strong_agree: 2,
            strong_multi_score: 70.0,
            loose_agree_score: 35.0,
            loose_score: 65.0,
            small_frac: 0.0,
            small_loose_agree_score: 26.0,
            small_loose_score: 45.0,
            loose_hits: 1,
            scene_min_frames: 12,
            frame_min_dim: 0.0,
            big_frac: 0.9,
            large_frac: 0.0,
            scene_big_frac: 0.9,
            grow_rate: 0.0,
            grow_cap: 0.0,
            vel_min: 0.0,
            vel_cap: 0.5,
            vel_span: 5,
            weak_grow_cap: 1e9,
            grow_max_frac: 0.0,
            min_agree_frac: 0.0,
            agree_free_strong: 3,
            large_strong_hits: 1,
            large_strong_frac: 0.0,
            weak_agree_frac: 0.0,
            weak_max_score: 0.0,
            big_score: 85.0,
            big_hits: 1,
            link_min_len: 0,
            link_dt: 40,
            link_dist: 1.2,
        }
    }
}

impl TrackerConfig {
    /// Settings for the multi-scale accurate detector ([`crate::MultiYuNet`]).
    /// `stride` = frames between detections; `min_dim` = shorter frame side in px.
    pub fn accurate(fps: f32, stride: u32, min_dim: u32) -> Self {
        Self {
            max_gap: 40 + stride,
            hold_before: 12,
            hold_after: 12,
            min_hits: 1,
            // lenient loose thresholds: a missed face is a leak, a stray box is only ugly
            loose_agree_score: 28.0,
            loose_score: 45.0,
            match_dist: 1.0,
            scene_gate: true,
            frame_min_dim: min_dim as f32,
            large_frac: 0.28,
            scene_big_frac: 0.28,
            grow_rate: 0.25,
            grow_cap: 1.5,
            weak_grow_cap: 1.5,
            grow_max_frac: 0.55,
            // a face-sized box is 15-30 % of the short side; wider ones need repeated strong hits
            big_frac: 0.4,
            big_hits: 5,
            big_score: 88.0,
            vel_min: 0.15,
            ..Self::default()
        }
        .with_fps(fps)
    }

    fn with_fps(mut self, fps: f32) -> Self {
        // keep holds around 0.55 s at any frame rate
        let h = (fps * 0.55).round().clamp(6.0, 36.0) as u32;
        self.hold_before = h;
        self.hold_after = h;
        self
    }
}

#[derive(Clone, Debug)]
struct Track {
    scene: u32,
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
    /// Frame indices that start a new scene. Tracks never cross them.
    cuts: Vec<u32>,
}

/// Final per-frame boxes (CSR layout: no per-frame allocations).
#[derive(Clone, Debug, Default)]
pub struct Plan {
    offsets: Vec<u32>,
    boxes: Vec<FaceBox>,
}

/// One accepted face track: the box to censor on every frame it covers (sorted, one per frame).
#[derive(Clone, Debug)]
pub struct PlanTrack {
    pub id: u32,
    pub items: Vec<(u32, FaceBox)>,
}

impl PlanTrack {
    /// Compress to keyframes `(frame, x, y, w, h)`: a frame is dropped when linear interpolation
    /// between its neighbours reproduces its box within `tol` × box size.
    pub fn to_keyframes(&self, tol: f32) -> Vec<[f32; 5]> {
        let it = &self.items;
        let mut keys: Vec<usize> = Vec::new();
        if it.is_empty() {
            return Vec::new();
        }
        keys.push(0);
        let mut i = 0;
        while i + 1 < it.len() {
            // extend the segment from `i` as far as every in-between box stays within tolerance
            let mut j = i + 1;
            while j + 1 < it.len() && it[j + 1].0 == it[j].0 + 1 && Self::fits(it, i, j + 1, tol) {
                j += 1;
            }
            keys.push(j);
            i = j;
        }
        keys.into_iter()
            .map(|k| {
                let (f, b) = it[k];
                [f as f32, b.x, b.y, b.w, b.h]
            })
            .collect()
    }

    fn fits(it: &[(u32, FaceBox)], a: usize, b: usize, tol: f32) -> bool {
        let (fa, ba) = it[a];
        let (fb, bb) = it[b];
        if fb - fa != (b - a) as u32 {
            return false; // a hole in the frames: not one segment
        }
        (a + 1..b).all(|k| {
            let (f, bx) = it[k];
            let l = lerp(&ba, &bb, (f - fa) as f32 / (fb - fa) as f32);
            let s = bx.w.max(bx.h) * tol;
            (l.x - bx.x).abs() <= s
                && (l.y - bx.y).abs() <= s
                && (l.w - bx.w).abs() <= s
                && (l.h - bx.h).abs() <= s
        })
    }

    /// Rebuild a track from keyframes `(frame, x, y, w, h)`; boxes between keys are interpolated,
    /// nothing is held outside the first/last key (add keys to extend). Keys need not be sorted.
    pub fn from_keyframes(id: u32, keys: &[[f32; 5]]) -> PlanTrack {
        let mut k: Vec<(u32, FaceBox)> = keys
            .iter()
            .filter(|v| v[0] >= 0.0)
            .map(|v| (v[0] as u32, FaceBox::new(v[1], v[2], v[3], v[4], 100.0)))
            .collect();
        k.sort_by_key(|(f, _)| *f);
        k.dedup_by_key(|(f, _)| *f);
        let mut items = Vec::new();
        for w in k.windows(2) {
            let ((fa, a), (fb, b)) = (w[0], w[1]);
            for f in fa..fb {
                items.push((f, lerp(&a, &b, (f - fa) as f32 / (fb - fa) as f32)));
            }
        }
        if let Some(&(f, b)) = k.last() {
            items.push((f, b));
        }
        PlanTrack { id, items }
    }
}

impl Plan {
    /// Build the per-frame plan from tracks (e.g. after a manual review). Frames >= `n` are dropped.
    pub fn from_tracks(n: usize, tracks: &[PlanTrack]) -> Plan {
        let mut items: Vec<(u32, FaceBox)> = tracks
            .iter()
            .flat_map(|t| t.items.iter().copied())
            .filter(|(f, _)| (*f as usize) < n)
            .collect();
        items.sort_by_key(|(f, _)| *f);
        let mut offsets = Vec::with_capacity(n + 1);
        let mut boxes = Vec::with_capacity(items.len());
        let mut it = items.into_iter().peekable();
        for f in 0..n as u32 {
            offsets.push(boxes.len() as u32);
            while let Some((_, b)) = it.next_if(|(fi, _)| *fi == f) {
                boxes.push(b);
            }
        }
        offsets.push(boxes.len() as u32);
        Plan { offsets, boxes }
    }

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
            cuts: Vec::new(),
        }
    }

    /// Declare that the *next* pushed frame starts a new scene (hard cut). Tracks are not carried
    /// across it: nothing is interpolated or held over a cut (that would paint a random wall
    /// and delay protection of the new faces).
    pub fn mark_cut(&mut self) {
        if self.frame > 0 && self.cuts.last() != Some(&self.frame) {
            self.cuts.push(self.frame);
        }
    }

    /// Raw tracks (scene, observations) before acceptance filtering. Dev/analysis only.
    pub fn raw_tracks(&self) -> Vec<(u32, Vec<(u32, FaceBox)>)> {
        self.tracks
            .iter()
            .map(|t| (t.scene, t.obs.clone()))
            .collect()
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
        let scene = self.cuts.len() as u32;

        // candidate pairs (cost, track, det)
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (ti, t) in self.tracks.iter().enumerate() {
            let (lf, last) = t.last();
            if t.scene != scene || f - lf > cfg.max_gap + 1 {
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
                    scene,
                    obs: vec![(f, *d)],
                    best_score: d.score,
                    vx: 0.0,
                    vy: 0.0,
                });
            }
        }

        // Causal output.
        let mut out = Vec::new();
        for t in self.tracks.iter().filter(|t| t.scene == scene) {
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

    /// `[start, end)` frame range of scene `sc`.
    fn scene_bounds(&self, sc: u32, n: u32) -> (u32, u32) {
        let start = if sc == 0 {
            0
        } else {
            self.cuts[sc as usize - 1]
        };
        let end = self.cuts.get(sc as usize).copied().unwrap_or(n);
        (start, end)
    }

    /// Decide which tracks are real faces.
    ///
    /// Plain mode (PICO): `min_hits` observations or one strong score.
    ///
    /// Gated mode (multi-scale YuNet): a track is kept when
    /// * it contains a *strong* hit (several scales agree and a high score), or
    /// * its scene is a "face scene" (enough frames with strong hits) and it has a loose hit.
    ///
    /// Giant boxes (> `big_frac` of the frame width) are only kept with a very confident hit:
    /// walls, floors and bowls of food are the typical giant false positives.
    fn accepted(&self, t: &Track, med_w: f32, face_scene: &[bool]) -> bool {
        let cfg = &self.cfg;
        if !cfg.scene_gate {
            return t.obs.len() as u32 >= cfg.min_hits || t.best_score >= cfg.strong_score;
        }
        let strong = |b: &FaceBox| b.agree >= cfg.strong_agree && b.score >= cfg.strong_multi_score;
        let ns = t.obs.iter().filter(|(_, b)| strong(b)).count();
        if cfg.frame_min_dim > 0.0 && med_w > cfg.big_frac * cfg.frame_min_dim {
            return t
                .obs
                .iter()
                .filter(|(_, b)| b.agree >= cfg.strong_agree && b.score >= cfg.big_score)
                .count()
                >= cfg.big_hits.max(1) as usize;
        }
        if cfg.large_frac > 0.0
            && cfg.frame_min_dim > 0.0
            && med_w > cfg.large_frac * cfg.frame_min_dim
            && (ns < cfg.large_strong_hits.max(1) as usize
                || (t.obs.len() >= 5
                    && (ns as f32) < cfg.large_strong_frac * t.obs.len() as f32))
        {
            return false;
        }
        if cfg.min_agree_frac > 0.0 && ns < cfg.agree_free_strong as usize {
            let n_ag = t.obs.iter().filter(|(_, b)| b.agree >= 1).count();
            if (n_ag as f32) < cfg.min_agree_frac * t.obs.len() as f32 {
                return false;
            }
        }
        if cfg.weak_agree_frac > 0.0 && ns == 0 && t.best_score < cfg.weak_max_score {
            let n_ag = t.obs.iter().filter(|(_, b)| b.agree >= 1).count();
            if (n_ag as f32) < cfg.weak_agree_frac * t.obs.len() as f32 {
                return false;
            }
        }
        if cfg.link_min_len > 0
            && ns == 0
            && t.obs.len() as u32 >= cfg.link_min_len
            && !self.linked_to_strong(t)
        {
            return false;
        }
        let scene_ok = face_scene.get(t.scene as usize).copied().unwrap_or(false);
        if !scene_ok && ns < 3 {
            return false;
        }
        ns >= 1
            || t.obs
                .iter()
                .filter(|(_, b)| {
                    let small = cfg.frame_min_dim > 0.0 && b.w < cfg.small_frac * cfg.frame_min_dim;
                    let (la, ls) = if small {
                        (cfg.small_loose_agree_score, cfg.small_loose_score)
                    } else {
                        (cfg.loose_agree_score, cfg.loose_score)
                    };
                    (b.agree >= 1 && b.score >= la) || b.score >= ls
                })
                .count() as u32
                >= cfg.loose_hits
    }

    /// Whether the track's first or last observation lies close (in time and space) to a strong
    /// observation of another track in the same scene.
    fn linked_to_strong(&self, t: &Track) -> bool {
        let cfg = &self.cfg;
        let ends = [t.obs[0], *t.obs.last().unwrap()];
        self.tracks.iter().any(|o| {
            o.scene == t.scene
                && o.obs.iter().any(|(fo, bo)| {
                    bo.agree >= cfg.strong_agree
                        && bo.score >= cfg.strong_multi_score
                        && ends.iter().any(|(fe, be)| {
                            fo.abs_diff(*fe) <= cfg.link_dt
                                && ((bo.cx() - be.cx()).powi(2) + (bo.cy() - be.cy()).powi(2))
                                    .sqrt()
                                    <= cfg.link_dist * bo.w.max(be.w)
                        })
                })
        })
    }

    /// Finish and build the full-hindsight plan (interpolation, hold before/after).
    /// Nothing is ever interpolated or held across a scene cut.
    pub fn finish(self) -> Plan {
        let n = self.frame;
        let tracks = self.finish_tracks();
        Plan::from_tracks(n as usize, &tracks)
    }

    /// Per-scene "face scene" flags: enough frames with a strong, non-giant detection.
    fn face_scenes(&self) -> Vec<bool> {
        let cfg = &self.cfg;
        let nscenes = self.cuts.len() + 1;
        let mut strong_frames = vec![0u32; nscenes];
        if cfg.scene_gate {
            let mut seen: Vec<(u32, u32)> = Vec::new(); // (scene, frame)
            for t in &self.tracks {
                for (f, b) in &t.obs {
                    let giant = cfg.frame_min_dim > 0.0
                        && b.w > cfg.scene_big_frac.min(cfg.big_frac) * cfg.frame_min_dim;
                    if b.agree >= cfg.strong_agree && b.score >= cfg.strong_multi_score && !giant {
                        seen.push((t.scene, *f));
                    }
                }
            }
            seen.sort_unstable();
            seen.dedup();
            for (sc, _) in seen {
                strong_frames[sc as usize] += 1;
            }
        }
        strong_frames
            .iter()
            .map(|&c| c >= cfg.scene_min_frames)
            .collect()
    }

    fn median_w(t: &Track) -> f32 {
        let mut ws: Vec<f32> = t.obs.iter().map(|(_, b)| b.w).collect();
        ws.sort_by(|a, b| a.total_cmp(b));
        ws[ws.len() / 2]
    }

    /// Whether each raw track (same order as [`Tracker::raw_tracks`]) is accepted. Dev/analysis only.
    pub fn accepted_flags(&self) -> Vec<bool> {
        let face_scene = self.face_scenes();
        self.tracks
            .iter()
            .map(|t| self.accepted(t, Self::median_w(t), &face_scene))
            .collect()
    }

    /// Like [`Tracker::finish`] but keeps the accepted tracks apart (for export / manual review).
    pub fn finish_tracks(self) -> Vec<PlanTrack> {
        let n = self.frame;
        let cfg = &self.cfg;
        let face_scene = self.face_scenes();

        let mut out: Vec<PlanTrack> = Vec::new();
        for t in &self.tracks {
            let mut items: Vec<(u32, FaceBox)> = Vec::new();
            let mut ws: Vec<f32> = t.obs.iter().map(|(_, b)| b.w).collect();
            ws.sort_by(|a, b| a.total_cmp(b));
            let med_w = ws[ws.len() / 2];
            if !self.accepted(t, med_w, &face_scene) {
                continue;
            }
            let obs = reject_size_outliers(&t.obs, cfg.max_size_ratio);
            if obs.is_empty() {
                continue;
            }
            let (s0, s1) = self.scene_bounds(t.scene, n);
            let has_strong = t
                .obs
                .iter()
                .any(|(_, b)| b.agree >= cfg.strong_agree && b.score >= cfg.strong_multi_score);
            let mut wcfg;
            let cfg = if has_strong {
                cfg
            } else {
                wcfg = cfg.clone();
                wcfg.grow_cap = wcfg.grow_cap.min(cfg.weak_grow_cap);
                &wcfg
            };
            // before
            let (f0, _) = obs[0];
            // A face first seen within ~1 s of a scene's start was almost surely there from the
            // very first frame (the first picture is the one a player shows as the thumbnail).
            let back = if f0 - s0 <= cfg.hold_before * 2 {
                f0 - s0
            } else {
                cfg.hold_before
            };
            for f in f0.saturating_sub(back).max(s0)..f0 {
                items.push((f, hold_box(&obs, 0, (f0 - f) as f32, false, cfg)));
            }
            for (pi, pair) in obs.windows(2).enumerate() {
                let ((fa, a), (fb, b)) = (pair[0], pair[1]);
                items.push((fa, a));
                let gap = fb - fa - 1;
                if gap == 0 {
                    continue;
                }
                if gap <= cfg.max_gap {
                    for f in fa + 1..fb {
                        let u = (f - fa) as f32 / (fb - fa) as f32;
                        let k = (f - fa).min(fb - f) as f32;
                        items.push((f, grow(&lerp(&a, &b, u), k, cfg)));
                    }
                } else {
                    // too long to trust interpolation: hold both ends, leave the middle alone
                    for f in fa + 1..(fa + 1 + cfg.hold_after).min(fb) {
                        items.push((f, hold_box(&obs, pi, (f - fa) as f32, true, cfg)));
                    }
                    for f in fb.saturating_sub(cfg.hold_before).max(fa + 1)..fb {
                        items.push((f, hold_box(&obs, pi + 1, (fb - f) as f32, false, cfg)));
                    }
                }
            }
            let (fl, bl) = *obs.last().unwrap();
            items.push((fl, bl));
            for f in fl + 1..(fl + 1 + cfg.hold_after).min(s1) {
                items.push((f, hold_box(&obs, obs.len() - 1, (f - fl) as f32, true, cfg)));
            }
            items.retain(|(f, _)| *f < n);
            items.sort_by_key(|(f, _)| *f);
            items.dedup_by_key(|(f, _)| *f);
            if !items.is_empty() {
                out.push(PlanTrack {
                    id: out.len() as u32,
                    items,
                });
            }
        }
        out
    }
}

/// Box for a frame `k` frames beyond observation `i` of `obs` with no detection of its own:
/// forward (`fwd`, after the observation) or backward (before it). Drifts along the recent
/// velocity of the track and grows with distance (see `vel_min`, `grow_rate`).
fn hold_box(obs: &[(u32, FaceBox)], i: usize, k: f32, fwd: bool, cfg: &TrackerConfig) -> FaceBox {
    let b = obs[i].1;
    let (mut vx, mut vy) = (0.0f32, 0.0f32);
    if cfg.vel_min > 0.0 && cfg.vel_span >= 2 {
        // observations on the side of the track the box is held *from*
        let (j0, j1) = if fwd {
            (i.saturating_sub(cfg.vel_span - 1), i)
        } else {
            (i, (i + cfg.vel_span - 1).min(obs.len() - 1))
        };
        let ((fa, a), (fb, c)) = (obs[j0], obs[j1]);
        if j1 > j0 && fb > fa {
            let dt = (fb - fa) as f32;
            vx = (c.cx() - a.cx()) / dt;
            vy = (c.cy() - a.cy()) / dt;
            let speed = vx.hypot(vy);
            if speed < cfg.vel_min * b.w {
                vx = 0.0;
                vy = 0.0;
            } else if speed > cfg.vel_cap * b.w {
                let s = cfg.vel_cap * b.w / speed;
                vx *= s;
                vy *= s;
            }
        }
    }
    let sign = if fwd { 1.0 } else { -1.0 };
    let moved = FaceBox::new(b.x + sign * vx * k, b.y + sign * vy * k, b.w, b.h, b.score)
        .with_agree(b.agree);
    grow(&moved, k, cfg)
}

/// Grow a held/interpolated box `k` frames away from a real detection (see `grow_rate`).
fn grow(b: &FaceBox, k: f32, cfg: &TrackerConfig) -> FaceBox {
    let mut g = (cfg.grow_rate * k).min(cfg.grow_cap);
    if cfg.grow_max_frac > 0.0 && cfg.frame_min_dim > 0.0 {
        // never inflate a box past a plausible head size (relative to the frame)
        let lim = (cfg.grow_max_frac * cfg.frame_min_dim).max(b.w);
        g = g.min(lim / b.w.max(1e-3) - 1.0);
    }
    if g <= 0.0 {
        return *b;
    }
    let (w, h) = (b.w * (1.0 + g), b.h * (1.0 + g));
    FaceBox::new(b.cx() - w * 0.5, b.cy() - h * 0.5, w, h, b.score).with_agree(b.agree)
}

fn lerp(a: &FaceBox, b: &FaceBox, u: f32) -> FaceBox {
    // Union-ish: interpolate centre and take the larger size so the face stays covered.
    let w = a.w * (1.0 - u) + b.w * u;
    let h = a.h * (1.0 - u) + b.h * u;
    let cx = a.cx() * (1.0 - u) + b.cx() * u;
    let cy = a.cy() * (1.0 - u) + b.cy() * u;
    FaceBox::new(cx - w * 0.5, cy - h * 0.5, w, h, a.score.min(b.score))
        .with_agree(a.agree.min(b.agree))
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
        // detected on frames 15,16, (miss 17,18,19), 20,21 — moving right 2px/frame
        let mut frames = vec![vec![]; 30];
        for f in [15u32, 16, 20, 21] {
            frames[f as usize] = vec![fb(100.0 + 2.0 * f as f32, 50.0, 40.0, 10.0)];
        }
        let p = plan(&frames);
        assert_eq!(p.frames(), 30);
        for f in 12..=25 {
            assert_eq!(p.frame(f).len(), 1, "frame {f} should be covered");
        }
        assert!(p.frame(11).is_empty() && p.frame(26).is_empty());
        // interpolated frame 18 ≈ x=136
        let b = p.frame(18)[0];
        assert!((b.x - 136.0).abs() < 0.5, "{b:?}");
        // hold-before uses first observation, hold-after the last
        assert_eq!(p.frame(12)[0].x, 130.0);
        assert_eq!(p.frame(25)[0].x, 142.0);
    }

    #[test]
    fn face_at_the_start_of_a_scene_is_covered_from_its_first_frame() {
        let mut frames = vec![vec![]; 20];
        for f in [5usize, 6] {
            frames[f] = vec![fb(100.0, 50.0, 40.0, 10.0)];
        }
        let p = plan(&frames); // hold_before = 3, but frame 5 is within 2x of the scene start
        for f in 0..=8 {
            assert_eq!(p.frame(f).len(), 1, "frame {f}");
        }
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
    fn keyframes_round_trip() {
        let mut frames = vec![vec![]; 30];
        for (f, fr) in frames.iter_mut().enumerate().take(20) {
            *fr = vec![fb(10.0 + 2.0 * f as f32, 50.0, 40.0, 99.0)];
        }
        let mut t = Tracker::new(cfg());
        for f in &frames {
            t.push(f);
        }
        let tracks = t.finish_tracks();
        assert_eq!(tracks.len(), 1);
        let keys = tracks[0].to_keyframes(0.02);
        assert!(
            keys.len() <= 4,
            "constant motion compresses: {}",
            keys.len()
        );
        let back = PlanTrack::from_keyframes(0, &keys);
        assert_eq!(back.items.len(), tracks[0].items.len());
        for ((fa, a), (fb2, b)) in back.items.iter().zip(&tracks[0].items) {
            assert_eq!(fa, fb2);
            assert!((a.x - b.x).abs() < 1.0 && (a.w - b.w).abs() < 1.0);
        }
        let plan = Plan::from_tracks(30, &[back]);
        assert_eq!(plan.frame(5).len(), 1);
        assert!(plan.frame(29).is_empty());
    }

    #[test]
    fn held_boxes_grow_with_distance_from_detection() {
        let mut frames = vec![vec![]; 30];
        for f in [10usize, 11] {
            frames[f] = vec![fb(100.0, 100.0, 40.0, 99.0)];
        }
        let mut c = cfg();
        c.hold_after = 6;
        c.grow_rate = 0.1;
        c.grow_cap = 0.5;
        let mut t = Tracker::new(c);
        for f in &frames {
            t.push(f);
        }
        let p = t.finish();
        let w = |f: usize| p.frame(f)[0].w;
        assert_eq!(w(11), 40.0);
        assert!(w(13) > w(12) && w(12) > 40.0);
        assert!((w(17) - 60.0).abs() < 0.01, "capped at +50 %: {}", w(17));
    }

    #[test]
    fn plan_out_of_range_is_empty() {
        let p = Plan::default();
        assert!(p.frame(5).is_empty());
    }
}
