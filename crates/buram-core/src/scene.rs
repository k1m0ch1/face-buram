//! Scene-cut detection.
//!
//! A face track must never carry across a cut: the next shot shows different people (or none),
//! so interpolating or holding a box over the cut paints a random wall (a false positive) and
//! delays protecting the *new* faces. Cuts are found by comparing a colour histogram
//! (hue × saturation, plus a value histogram for dark/grey frames) of consecutive frames with the
//! Bhattacharyya distance, the same measure OpenCV's `compareHist` exposes.
//!
//! The signature is computed from at most ~64×64 sampled pixels, so it is cheap and needs no
//! allocation per frame.

const HB: usize = 16; // hue bins
const SB: usize = 4; // saturation bins
const VB: usize = 8; // value bins
const N: usize = HB * SB + VB;
const SAMPLES: usize = 64;

/// Default Bhattacharyya distance above which two consecutive frames are a cut.
pub const DEFAULT_CUT_THRESHOLD: f32 = 0.25;

#[derive(Clone)]
pub struct SceneCutDetector {
    prev: [f32; N],
    have_prev: bool,
    pub threshold: f32,
}

impl Default for SceneCutDetector {
    fn default() -> Self {
        Self::new(DEFAULT_CUT_THRESHOLD)
    }
}

fn signature(w: usize, h: usize, px: impl Fn(usize, usize) -> (u8, u8, u8), out: &mut [f32; N]) {
    out.fill(0.0);
    let (sx, sy) = ((w / SAMPLES).max(1), (h / SAMPLES).max(1));
    let mut n = 0.0f32;
    let mut y = sy / 2;
    while y < h {
        let mut x = sx / 2;
        while x < w {
            let (r, g, b) = px(x, y);
            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let v = mx as usize;
            out[HB * SB + v * VB / 256] += 1.0;
            let d = (mx - mn) as f32;
            if d > 12.0 {
                // chromatic pixel: hue in [0,6)
                let (rf, gf, bf) = (r as f32, g as f32, b as f32);
                let mut hue = if mx == r {
                    (gf - bf) / d
                } else if mx == g {
                    2.0 + (bf - rf) / d
                } else {
                    4.0 + (rf - gf) / d
                };
                if hue < 0.0 {
                    hue += 6.0;
                }
                let hb = ((hue / 6.0 * HB as f32) as usize).min(HB - 1);
                let s = d / mx.max(1) as f32;
                let sb = ((s * SB as f32) as usize).min(SB - 1);
                out[hb * SB + sb] += 1.0;
            }
            n += 1.0;
            x += sx;
        }
        y += sy;
    }
    if n > 0.0 {
        for v in out.iter_mut() {
            *v /= 2.0 * n; // each pixel adds to the value histogram and (maybe) one colour bin
        }
    }
}

fn bhattacharyya(a: &[f32; N], b: &[f32; N]) -> f32 {
    let (sa, sb): (f32, f32) = (a.iter().sum(), b.iter().sum());
    if sa <= 0.0 || sb <= 0.0 {
        return 0.0;
    }
    let bc: f32 = a.iter().zip(b).map(|(x, y)| (x * y).sqrt()).sum::<f32>() / (sa * sb).sqrt();
    (1.0 - bc).max(0.0).sqrt()
}

impl SceneCutDetector {
    pub fn new(threshold: f32) -> Self {
        Self {
            prev: [0.0; N],
            have_prev: false,
            threshold,
        }
    }

    /// Forget the previous frame (e.g. when frames are skipped).
    pub fn reset(&mut self) {
        self.have_prev = false;
    }

    fn step(&mut self, cur: [f32; N]) -> bool {
        let cut = self.have_prev && bhattacharyya(&self.prev, &cur) > self.threshold;
        self.prev = cur;
        self.have_prev = true;
        cut
    }

    /// Feed an RGBA frame; `true` when this frame starts a new scene.
    pub fn push_rgba(&mut self, rgba: &[u8], w: u32, h: u32) -> bool {
        let (wu, hu) = (w as usize, h as usize);
        if rgba.len() < wu * hu * 4 || wu == 0 || hu == 0 {
            return false;
        }
        let mut s = [0.0; N];
        signature(
            wu,
            hu,
            |x, y| {
                let p = (y * wu + x) * 4;
                (rgba[p], rgba[p + 1], rgba[p + 2])
            },
            &mut s,
        );
        self.step(s)
    }

    /// Feed an 8-bit gray frame.
    pub fn push_gray(&mut self, gray: &[u8], w: u32, h: u32) -> bool {
        let (wu, hu) = (w as usize, h as usize);
        if gray.len() < wu * hu || wu == 0 || hu == 0 {
            return false;
        }
        let mut s = [0.0; N];
        signature(
            wu,
            hu,
            |x, y| {
                let g = gray[y * wu + x];
                (g, g, g)
            },
            &mut s,
        );
        self.step(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(r: u8, g: u8, b: u8, n: usize) -> Vec<u8> {
        (0..n * n).flat_map(|_| [r, g, b, 255]).collect()
    }

    #[test]
    fn detects_a_cut_but_not_noise() {
        let mut d = SceneCutDetector::default();
        let a = flat(200, 40, 40, 128);
        assert!(!d.push_rgba(&a, 128, 128));
        let mut a2 = a.clone();
        for p in a2.chunks_mut(4).step_by(7) {
            p[0] = 190; // slight change
        }
        assert!(!d.push_rgba(&a2, 128, 128));
        let b = flat(30, 60, 220, 128);
        assert!(d.push_rgba(&b, 128, 128), "red → blue is a cut");
        assert!(!d.push_rgba(&b, 128, 128));
    }

    #[test]
    fn gray_frames_work() {
        let mut d = SceneCutDetector::default();
        assert!(!d.push_gray(&vec![20u8; 64 * 64], 64, 64));
        assert!(d.push_gray(&vec![230u8; 64 * 64], 64, 64));
    }
}
