//! Irreversible censoring (RESEARCH.md §2).
//!
//! Secure modes (`Solid`, `Noise`, `SyntheticBlur`, `Emoji`) write pixels that are computed
//! **without reading any pixel inside the censored shape**: mutual information with the
//! original face is zero. `SyntheticBlur` only looks at a thin ring *outside* the padded box
//! (background, not face) to pick a matching colour.
//!
//! Classic `Pixelate` / `Blur` are deterministic functions of the face pixels, hence
//! reversible in principle (Revelio, arXiv:2506.12344 and others). They are refused unless
//! [`CensorOptions::allow_insecure`] is set.
//!
//! Noise comes from a ChaCha20 CSPRNG seeded by the *caller* with OS entropy
//! (`getrandom` in the CLI, `crypto.getRandomValues` in the browser) — never derived from the image.

use crate::geom::FaceBox;
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};

/// How a face region is censored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Flat fill. Strongest and the default.
    Solid([u8; 3]),
    /// Fresh CSPRNG noise every call (every frame).
    Noise,
    /// Looks like blur, but is random smooth noise tinted with the surrounding colour.
    SyntheticBlur,
    /// Smiley sticker.
    Emoji,
    /// ⚠ insecure: block average of the real face.
    Pixelate,
    /// ⚠ insecure: box-blur approximation of Gaussian blur of the real face.
    Blur,
}

impl Mode {
    /// `true` when output provably carries no information about the original face pixels.
    pub fn is_secure(&self) -> bool {
        !matches!(self, Mode::Pixelate | Mode::Blur)
    }

    /// Parse a CLI/UI name: `solid`, `noise`, `synthetic-blur`, `emoji`, `pixelate`, `blur`.
    pub fn parse(s: &str) -> Option<Mode> {
        Some(match s.to_ascii_lowercase().as_str() {
            "solid" => Mode::Solid([0, 0, 0]),
            "noise" => Mode::Noise,
            "synthetic-blur" | "synthetic" | "safe-blur" => Mode::SyntheticBlur,
            "emoji" | "sticker" => Mode::Emoji,
            "pixelate" => Mode::Pixelate,
            "blur" => Mode::Blur,
            _ => return None,
        })
    }

    pub fn name(&self) -> &'static str {
        match self {
            Mode::Solid(_) => "solid",
            Mode::Noise => "noise",
            Mode::SyntheticBlur => "synthetic-blur",
            Mode::Emoji => "emoji",
            Mode::Pixelate => "pixelate",
            Mode::Blur => "blur",
        }
    }
}

/// Shape painted over each box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Ellipse inscribed in the (padded) box.
    Ellipse,
    Rect,
}

#[derive(Clone, Copy, Debug)]
pub struct CensorOptions {
    pub mode: Mode,
    pub shape: Shape,
    /// Box growth applied before painting. Default 0.5: an inscribed ellipse only covers the
    /// corners of the detection box when padding >= 0.414, and hair/ears/jaw are identity cues.
    pub padding: f32,
    /// 0..=1. Synthetic blur: noise amplitude/coarseness; pixelate block / blur radius.
    pub strength: f32,
    /// Must be `true` to use `Pixelate` / `Blur`.
    pub allow_insecure: bool,
}

impl Default for CensorOptions {
    fn default() -> Self {
        Self {
            mode: Mode::Solid([0, 0, 0]),
            shape: Shape::Ellipse,
            padding: 0.5,
            strength: 0.6,
            allow_insecure: false,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum CensorError {
    /// Insecure mode requested without `allow_insecure`.
    InsecureModeNotAllowed(&'static str),
    BadBuffer,
}

impl core::fmt::Display for CensorError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            CensorError::InsecureModeNotAllowed(m) => write!(
                f,
                "mode '{m}' is reversible and insecure; pass --allow-insecure (or tick the insecure toggle) to use it"
            ),
            CensorError::BadBuffer => write!(f, "rgba buffer length does not match width*height*4"),
        }
    }
}

impl std::error::Error for CensorError {}

/// Censoring engine; owns the CSPRNG and reusable scratch buffers.
pub struct Censor {
    rng: ChaCha20Rng,
    row: Vec<u8>,
    tmp: Vec<u8>,
    tmp2: Vec<u8>,
    grid: Vec<u8>,
}

/// Axis-aligned region of the frame plus its ellipse geometry (in frame pixel coords).
struct Region {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    shape: Shape,
}

impl Region {
    fn w(&self) -> usize {
        (self.x1 - self.x0) as usize
    }
    fn h(&self) -> usize {
        (self.y1 - self.y0) as usize
    }
    /// Covered `[start, end)` x-span on row `y` (in frame coords), if any.
    fn span(&self, y: u32) -> Option<(u32, u32)> {
        match self.shape {
            Shape::Rect => Some((self.x0, self.x1)),
            Shape::Ellipse => {
                let dy = (y as f32 + 0.5 - self.cy) / self.ry;
                let t = 1.0 - dy * dy;
                if t <= 0.0 {
                    return None;
                }
                let hs = self.rx * t.sqrt();
                let s = ((self.cx - hs + 0.5).floor().max(self.x0 as f32)) as u32;
                let e = ((self.cx + hs + 0.5).floor().min(self.x1 as f32)) as u32;
                (e > s).then_some((s, e))
            }
        }
    }
    /// Normalised ellipse coordinates (-1..1) of pixel centre.
    fn uv(&self, x: u32, y: u32) -> (f32, f32) {
        (
            (x as f32 + 0.5 - self.cx) / self.rx,
            (y as f32 + 0.5 - self.cy) / self.ry,
        )
    }
}

impl Censor {
    /// `seed` MUST come from an OS CSPRNG, never from image data.
    pub fn new(seed: [u8; 32]) -> Self {
        Self {
            rng: ChaCha20Rng::from_seed(seed),
            row: Vec::new(),
            tmp: Vec::new(),
            tmp2: Vec::new(),
            grid: Vec::new(),
        }
    }

    /// Replace the seed (e.g. per video) — still must be OS entropy.
    pub fn reseed(&mut self, seed: [u8; 32]) {
        self.rng = ChaCha20Rng::from_seed(seed);
    }

    /// Censor every box in `boxes` in place. `rgba` is `w*h*4` bytes.
    pub fn censor(
        &mut self,
        rgba: &mut [u8],
        w: u32,
        h: u32,
        boxes: &[FaceBox],
        opts: &CensorOptions,
    ) -> Result<(), CensorError> {
        if rgba.len() != (w as usize) * (h as usize) * 4 {
            return Err(CensorError::BadBuffer);
        }
        if !opts.mode.is_secure() && !opts.allow_insecure {
            return Err(CensorError::InsecureModeNotAllowed(opts.mode.name()));
        }
        let strength = opts.strength.clamp(0.0, 1.0);
        for b in boxes {
            let p = b.padded(opts.padding.max(0.0));
            let Some((x0, y0, x1, y1)) = p.clip(w, h) else {
                continue;
            };
            let reg = Region {
                x0,
                y0,
                x1,
                y1,
                cx: p.cx(),
                cy: p.cy(),
                rx: p.w * 0.5,
                ry: p.h * 0.5,
                shape: opts.shape,
            };
            match opts.mode {
                Mode::Solid(c) => fill_solid(rgba, w, &reg, c),
                Mode::Noise => self.fill_noise(rgba, w, &reg),
                Mode::SyntheticBlur => self.fill_synthetic(rgba, w, h, &reg, strength),
                Mode::Emoji => fill_emoji(rgba, w, &reg),
                Mode::Pixelate => self.pixelate(rgba, w, &reg, strength),
                Mode::Blur => self.blur(rgba, w, &reg, strength),
            }
        }
        Ok(())
    }

    fn fill_noise(&mut self, rgba: &mut [u8], w: u32, reg: &Region) {
        for y in reg.y0..reg.y1 {
            let Some((s, e)) = reg.span(y) else { continue };
            let n = (e - s) as usize;
            self.row.resize(n * 3, 0);
            self.rng.fill_bytes(&mut self.row);
            let base = (y as usize * w as usize + s as usize) * 4;
            for (i, px) in rgba[base..base + n * 4].chunks_exact_mut(4).enumerate() {
                px[..3].copy_from_slice(&self.row[i * 3..i * 3 + 3]);
                px[3] = 255;
            }
        }
    }

    fn fill_synthetic(&mut self, rgba: &mut [u8], w: u32, h: u32, reg: &Region, strength: f32) {
        // 1) colours from a thin ring OUTSIDE the padded bounding rect (never the face).
        let [left, right, top, bottom] = ring_colours(rgba, w, h, reg);
        // 2) coarse random grid (smooth blobs) + fine grain, all from the CSPRNG.
        let cells = 3 + ((1.0 - strength) * 5.0) as usize; // 3..8 cells across
        let gdim = cells + 1;
        self.grid.resize(gdim * gdim * 3, 0);
        self.rng.fill_bytes(&mut self.grid);
        let amp = 18.0 + 42.0 * strength;
        let (rw, rh) = (reg.w() as f32, reg.h() as f32);
        for y in reg.y0..reg.y1 {
            let Some((s, e)) = reg.span(y) else { continue };
            let n = (e - s) as usize;
            self.row.resize(n, 0);
            self.rng.fill_bytes(&mut self.row); // fine grain
            let v = (y - reg.y0) as f32 / rh;
            let gy = v * cells as f32;
            let (iy, fy) = (gy as usize, smooth(gy.fract()));
            let (iy, fy) = if iy >= cells {
                (cells - 1, 1.0)
            } else {
                (iy, fy)
            };
            let base = (y as usize * w as usize + s as usize) * 4;
            for i in 0..n {
                let x = s + i as u32;
                let u = (x - reg.x0) as f32 / rw;
                let gx = u * cells as f32;
                let (ix, fx) = (gx as usize, smooth(gx.fract()));
                let (ix, fx) = if ix >= cells {
                    (cells - 1, 1.0)
                } else {
                    (ix, fx)
                };
                let mut out = [0u8; 3];
                for (c, o) in out.iter_mut().enumerate() {
                    let g = |gx: usize, gy: usize| self.grid[(gy * gdim + gx) * 3 + c] as f32;
                    let top_row = g(ix, iy) * (1.0 - fx) + g(ix + 1, iy) * fx;
                    let bot_row = g(ix, iy + 1) * (1.0 - fx) + g(ix + 1, iy + 1) * fx;
                    let noise = (top_row * (1.0 - fy) + bot_row * fy - 127.5) / 127.5; // -1..1
                    let horiz = left[c] * (1.0 - u) + right[c] * u;
                    let vert = top[c] * (1.0 - v) + bottom[c] * v;
                    let grain = (self.row[i] as f32 - 127.5) / 127.5 * 6.0;
                    let val = (horiz + vert) * 0.5 + noise * amp + grain;
                    *o = val.clamp(0.0, 255.0) as u8;
                }
                let px = &mut rgba[base + i * 4..base + i * 4 + 4];
                px[..3].copy_from_slice(&out);
                px[3] = 255;
            }
        }
    }

    /// ⚠ insecure. Block-average of the real pixels.
    fn pixelate(&mut self, rgba: &mut [u8], w: u32, reg: &Region, strength: f32) {
        let (rw, rh) = (reg.w(), reg.h());
        let block = ((rw.min(rh) as f32 * (0.04 + 0.2 * strength)) as usize).max(2);
        self.copy_out(rgba, w, reg);
        let tmp = &mut self.tmp;
        for by in (0..rh).step_by(block) {
            for bx in (0..rw).step_by(block) {
                let (ye, xe) = ((by + block).min(rh), (bx + block).min(rw));
                let mut sum = [0u32; 3];
                for y in by..ye {
                    for x in bx..xe {
                        for (c, s) in sum.iter_mut().enumerate() {
                            *s += tmp[(y * rw + x) * 4 + c] as u32;
                        }
                    }
                }
                let cnt = ((ye - by) * (xe - bx)) as u32;
                for y in by..ye {
                    for x in bx..xe {
                        for (c, s) in sum.iter().enumerate() {
                            tmp[(y * rw + x) * 4 + c] = (s / cnt) as u8;
                        }
                    }
                }
            }
        }
        self.copy_back(rgba, w, reg);
    }

    /// ⚠ insecure. Three box-blur passes ≈ Gaussian.
    fn blur(&mut self, rgba: &mut [u8], w: u32, reg: &Region, strength: f32) {
        let (rw, rh) = (reg.w(), reg.h());
        let radius = ((rw.min(rh) as f32 * (0.03 + 0.15 * strength)) as usize).max(1);
        self.copy_out(rgba, w, reg);
        self.tmp2.resize(self.tmp.len(), 0);
        for _ in 0..3 {
            box_blur_pass(&self.tmp, &mut self.tmp2, rw, rh, radius, true);
            box_blur_pass(&self.tmp2, &mut self.tmp, rw, rh, radius, false);
        }
        self.copy_back(rgba, w, reg);
    }

    fn copy_out(&mut self, rgba: &[u8], w: u32, reg: &Region) {
        let (rw, rh) = (reg.w(), reg.h());
        self.tmp.resize(rw * rh * 4, 0);
        for y in 0..rh {
            let src = ((reg.y0 as usize + y) * w as usize + reg.x0 as usize) * 4;
            self.tmp[y * rw * 4..(y + 1) * rw * 4].copy_from_slice(&rgba[src..src + rw * 4]);
        }
    }

    fn copy_back(&mut self, rgba: &mut [u8], w: u32, reg: &Region) {
        let rw = reg.w();
        for y in reg.y0..reg.y1 {
            let Some((s, e)) = reg.span(y) else { continue };
            let n = (e - s) as usize;
            let src = ((y - reg.y0) as usize * rw + (s - reg.x0) as usize) * 4;
            let dst = (y as usize * w as usize + s as usize) * 4;
            rgba[dst..dst + n * 4].copy_from_slice(&self.tmp[src..src + n * 4]);
        }
    }
}

fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn fill_solid(rgba: &mut [u8], w: u32, reg: &Region, c: [u8; 3]) {
    for y in reg.y0..reg.y1 {
        let Some((s, e)) = reg.span(y) else { continue };
        let base = (y as usize * w as usize + s as usize) * 4;
        for px in rgba[base..base + (e - s) as usize * 4].chunks_exact_mut(4) {
            px[..3].copy_from_slice(&c);
            px[3] = 255;
        }
    }
}

/// Smiley sticker drawn analytically inside the ellipse. Reads no source pixels.
fn fill_emoji(rgba: &mut [u8], w: u32, reg: &Region) {
    for y in reg.y0..reg.y1 {
        let Some((s, e)) = reg.span(y) else { continue };
        for x in s..e {
            let (u, v) = reg.uv(x, y);
            let r2 = u * u + v * v;
            let col: [u8; 3] = if r2 > 1.0 {
                continue;
            } else if r2 > 0.86 {
                [190, 120, 0] // outline
            } else {
                let eye = |ex: f32| {
                    let (a, b) = ((u - ex) / 0.11, (v + 0.22) / 0.17);
                    a * a + b * b <= 1.0
                };
                let mr = (u * u + (v + 0.05) * (v + 0.05)).sqrt();
                if eye(-0.34) || eye(0.34) || (v > 0.18 && (0.5..0.62).contains(&mr)) {
                    [40, 25, 10]
                } else {
                    [255, 208, 48]
                }
            };
            let o = (y as usize * w as usize + x as usize) * 4;
            rgba[o..o + 3].copy_from_slice(&col);
            rgba[o + 3] = 255;
        }
    }
}

/// Average colour of a thin strip just outside each side of the region: `[left, right, top, bottom]`.
/// Sides that touch the frame edge borrow from the opposite side; with no ring at all → mid grey.
fn ring_colours(rgba: &[u8], w: u32, h: u32, reg: &Region) -> [[f32; 3]; 4] {
    const T: u32 = 3;
    let sample = |pts: &mut dyn Iterator<Item = (u32, u32)>| -> Option<[f32; 3]> {
        let (mut s, mut n) = ([0f32; 3], 0f32);
        for (x, y) in pts {
            let o = (y as usize * w as usize + x as usize) * 4;
            for (c, sc) in s.iter_mut().enumerate() {
                *sc += rgba[o + c] as f32;
            }
            n += 1.0;
        }
        (n > 0.0).then(|| [s[0] / n, s[1] / n, s[2] / n])
    };
    let xstep = ((reg.x1 - reg.x0) / 24).max(1) as usize;
    let ystep = ((reg.y1 - reg.y0) / 24).max(1) as usize;
    let left = (reg.x0 > 0).then(|| {
        let xs = reg.x0.saturating_sub(T)..reg.x0;
        sample(&mut xs.flat_map(|x| (reg.y0..reg.y1).step_by(ystep).map(move |y| (x, y))))
    });
    let right = (reg.x1 < w).then(|| {
        let xs = reg.x1..(reg.x1 + T).min(w);
        sample(&mut xs.flat_map(|x| (reg.y0..reg.y1).step_by(ystep).map(move |y| (x, y))))
    });
    let top = (reg.y0 > 0).then(|| {
        let ys = reg.y0.saturating_sub(T)..reg.y0;
        sample(&mut ys.flat_map(|y| (reg.x0..reg.x1).step_by(xstep).map(move |x| (x, y))))
    });
    let bottom = (reg.y1 < h).then(|| {
        let ys = reg.y1..(reg.y1 + T).min(h);
        sample(&mut ys.flat_map(|y| (reg.x0..reg.x1).step_by(xstep).map(move |x| (x, y))))
    });
    let (left, right, top, bottom) = (
        left.flatten(),
        right.flatten(),
        top.flatten(),
        bottom.flatten(),
    );
    let any = [left, right, top, bottom].into_iter().flatten().fold(
        ([0f32; 3], 0f32),
        |(mut a, n), c| {
            for i in 0..3 {
                a[i] += c[i];
            }
            (a, n + 1.0)
        },
    );
    let mean = if any.1 > 0.0 {
        [any.0[0] / any.1, any.0[1] / any.1, any.0[2] / any.1]
    } else {
        [128.0; 3]
    };
    [
        left.or(right).unwrap_or(mean),
        right.or(left).unwrap_or(mean),
        top.or(bottom).unwrap_or(mean),
        bottom.or(top).unwrap_or(mean),
    ]
}

/// Running-sum box blur along one axis over an RGBA buffer (edge-clamped). Alpha is carried through.
fn box_blur_pass(src: &[u8], dst: &mut [u8], w: usize, h: usize, r: usize, horizontal: bool) {
    let (len, lines) = if horizontal { (w, h) } else { (h, w) };
    let idx = |line: usize, i: usize| -> usize {
        if horizontal {
            (line * w + i) * 4
        } else {
            (i * w + line) * 4
        }
    };
    let win = (2 * r + 1) as u32;
    for line in 0..lines {
        let mut sum = [0u32; 3];
        for k in 0..=2 * r {
            let i = k.saturating_sub(r).min(len - 1);
            for (c, s) in sum.iter_mut().enumerate() {
                *s += src[idx(line, i) + c] as u32;
            }
        }
        for i in 0..len {
            let o = idx(line, i);
            for (c, s) in sum.iter().enumerate() {
                dst[o + c] = (s / win) as u8;
            }
            dst[o + 3] = src[o + 3];
            let add = (i + r + 1).min(len - 1);
            let sub = i.saturating_sub(r);
            for (c, s) in sum.iter_mut().enumerate() {
                *s = *s + src[idx(line, add) + c] as u32 - src[idx(line, sub) + c] as u32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 120;
    const H: u32 = 100;
    const FACE: FaceBox = FaceBox {
        x: 40.0,
        y: 30.0,
        w: 40.0,
        h: 40.0,
        score: 1.0,
        agree: 0,
    };

    /// Fixed background everywhere; inside the padded ellipse we paint a `face_seed`-dependent pattern.
    fn image(face_seed: u8) -> Vec<u8> {
        let mut v = vec![0u8; (W * H * 4) as usize];
        for y in 0..H {
            for x in 0..W {
                let o = ((y * W + x) * 4) as usize;
                let (dx, dy) = ((x as f32 - 60.0) / 30.0, (y as f32 - 50.0) / 30.0);
                let inside = dx * dx + dy * dy < 0.95;
                let c = if inside {
                    [
                        (x as u8).wrapping_mul(face_seed),
                        (y as u8).wrapping_add(face_seed),
                        face_seed,
                    ]
                } else {
                    [90, 120, 200]
                };
                v[o..o + 3].copy_from_slice(&c);
                v[o + 3] = 255;
            }
        }
        v
    }

    fn opts(mode: Mode) -> CensorOptions {
        CensorOptions {
            mode,
            ..Default::default()
        }
    }

    fn run(mode: Mode, seed: u8, face_seed: u8) -> Vec<u8> {
        let mut img = image(face_seed);
        Censor::new([seed; 32])
            .censor(&mut img, W, H, &[FACE], &opts(mode))
            .unwrap();
        img
    }

    #[test]
    fn insecure_modes_need_flag() {
        let mut img = image(7);
        let mut c = Censor::new([1; 32]);
        for m in [Mode::Pixelate, Mode::Blur] {
            assert_eq!(
                c.censor(&mut img, W, H, &[FACE], &opts(m)),
                Err(CensorError::InsecureModeNotAllowed(m.name()))
            );
            assert!(c
                .censor(
                    &mut img,
                    W,
                    H,
                    &[FACE],
                    &CensorOptions {
                        allow_insecure: true,
                        ..opts(m)
                    }
                )
                .is_ok());
        }
        assert_eq!(
            c.censor(&mut img[..10], W, H, &[FACE], &opts(Mode::Noise)),
            Err(CensorError::BadBuffer)
        );
    }

    #[test]
    fn secure_modes_do_not_depend_on_face_pixels() {
        // Same seed + same surroundings, completely different face content ⇒ identical output.
        for m in [
            Mode::Solid([10, 20, 30]),
            Mode::Noise,
            Mode::SyntheticBlur,
            Mode::Emoji,
        ] {
            assert!(m.is_secure());
            assert_eq!(run(m, 9, 3), run(m, 9, 201), "{m:?} leaked face pixels");
        }
    }

    #[test]
    fn insecure_modes_do_depend_on_face_pixels() {
        let go = |face| {
            let mut img = image(face);
            Censor::new([9; 32])
                .censor(
                    &mut img,
                    W,
                    H,
                    &[FACE],
                    &CensorOptions {
                        mode: Mode::Pixelate,
                        allow_insecure: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            img
        };
        assert_ne!(go(3), go(201));
    }

    #[test]
    fn noise_is_fresh_each_call_and_seed_dependent() {
        let mut c = Censor::new([5; 32]);
        let (mut a, mut b) = (image(1), image(1));
        c.censor(&mut a, W, H, &[FACE], &opts(Mode::Noise)).unwrap();
        c.censor(&mut b, W, H, &[FACE], &opts(Mode::Noise)).unwrap();
        assert_ne!(a, b, "consecutive frames must get different noise");
        assert_ne!(run(Mode::Noise, 1, 1), run(Mode::Noise, 2, 1));
    }

    #[test]
    fn pixels_outside_region_untouched_and_center_covered() {
        let orig = image(77);
        for m in [
            Mode::Solid([0, 0, 0]),
            Mode::Noise,
            Mode::SyntheticBlur,
            Mode::Emoji,
        ] {
            let out = run(m, 4, 77);
            // far corner untouched
            assert_eq!(&out[..4], &orig[..4]);
            let last = ((H * W - 1) * 4) as usize;
            assert_eq!(&out[last..last + 4], &orig[last..last + 4]);
            // whole padded ellipse region changed vs. original (spot-check centre + face corner)
            for (x, y) in [(60u32, 50u32), (42, 32), (78, 68), (60, 31)] {
                let o = ((y * W + x) * 4) as usize;
                assert_ne!(&out[o..o + 3], &orig[o..o + 3], "{m:?} at {x},{y}");
            }
        }
    }

    #[test]
    fn ellipse_covers_detection_box_corners_by_default() {
        let out = run(Mode::Solid([1, 2, 3]), 0, 50);
        for (x, y) in [(40u32, 30u32), (79, 30), (40, 69), (79, 69)] {
            let o = ((y * W + x) * 4) as usize;
            assert_eq!(&out[o..o + 3], &[1, 2, 3], "corner {x},{y} not covered");
        }
    }

    #[test]
    fn box_outside_frame_is_safe() {
        let mut img = image(1);
        let weird = [
            FaceBox::new(-50.0, -50.0, 60.0, 60.0, 1.0),
            FaceBox::new(110.0, 90.0, 60.0, 60.0, 1.0),
            FaceBox::new(500.0, 500.0, 5.0, 5.0, 1.0),
            FaceBox::new(10.0, 10.0, 0.0, 0.0, 1.0),
        ];
        let mut c = Censor::new([3; 32]);
        for m in [
            Mode::Solid([0; 3]),
            Mode::Noise,
            Mode::SyntheticBlur,
            Mode::Emoji,
            Mode::Pixelate,
            Mode::Blur,
        ] {
            c.censor(
                &mut img,
                W,
                H,
                &weird,
                &CensorOptions {
                    mode: m,
                    allow_insecure: true,
                    ..Default::default()
                },
            )
            .unwrap();
        }
    }

    #[test]
    fn synthetic_blur_matches_surroundings() {
        let out = run(Mode::SyntheticBlur, 6, 12);
        // average colour of the region should be near the surrounding (90,120,200)
        let mut sum = [0f32; 3];
        let mut n = 0f32;
        for y in 40..60 {
            for x in 50..70 {
                let o = ((y * W + x) * 4) as usize;
                for c in 0..3 {
                    sum[c] += out[o + c] as f32;
                }
                n += 1.0;
            }
        }
        let avg = [sum[0] / n, sum[1] / n, sum[2] / n];
        assert!(
            (avg[0] - 90.0).abs() < 60.0 && (avg[2] - 200.0).abs() < 60.0,
            "{avg:?}"
        );
    }

    #[test]
    fn mode_parse_roundtrip() {
        for n in [
            "solid",
            "noise",
            "synthetic-blur",
            "emoji",
            "pixelate",
            "blur",
        ] {
            assert_eq!(Mode::parse(n).unwrap().name(), n);
        }
        assert!(Mode::parse("nope").is_none());
    }
}
