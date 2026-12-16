//! Tiny geometry helpers shared by detector, tracker and censor code.

/// Axis-aligned box in source-pixel coordinates (may extend outside the frame).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    /// Detector confidence (cluster score). Tracker output carries the best score seen.
    pub score: f32,
    /// Number of *other* detector scales that found the same face (multi-scale YuNet); 0 otherwise.
    pub agree: u8,
}

impl FaceBox {
    pub fn new(x: f32, y: f32, w: f32, h: f32, score: f32) -> Self {
        Self {
            x,
            y,
            w,
            h,
            score,
            agree: 0,
        }
    }

    pub fn with_agree(mut self, agree: u8) -> Self {
        self.agree = agree;
        self
    }

    pub fn cx(&self) -> f32 {
        self.x + self.w * 0.5
    }

    pub fn cy(&self) -> f32 {
        self.y + self.h * 0.5
    }

    pub fn area(&self) -> f32 {
        self.w.max(0.0) * self.h.max(0.0)
    }

    /// Grow around the centre by `frac` of the size on every side (0.4 => +40 % each axis total ×1.4).
    pub fn padded(&self, frac: f32) -> Self {
        let nw = self.w * (1.0 + frac);
        let nh = self.h * (1.0 + frac);
        Self {
            x: self.cx() - nw * 0.5,
            y: self.cy() - nh * 0.5,
            w: nw,
            h: nh,
            score: self.score,
            agree: self.agree,
        }
    }

    /// Intersection-over-union with another box.
    pub fn iou(&self, o: &FaceBox) -> f32 {
        let ix = (self.x + self.w).min(o.x + o.w) - self.x.max(o.x);
        let iy = (self.y + self.h).min(o.y + o.h) - self.y.max(o.y);
        if ix <= 0.0 || iy <= 0.0 {
            return 0.0;
        }
        let inter = ix * iy;
        let union = self.area() + o.area() - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }

    /// Integer pixel rectangle clipped to a `w`×`h` frame: `(x0, y0, x1, y1)` exclusive end.
    pub fn clip(&self, w: u32, h: u32) -> Option<(u32, u32, u32, u32)> {
        let x0 = self.x.floor().max(0.0);
        let y0 = self.y.floor().max(0.0);
        let x1 = (self.x + self.w).ceil().min(w as f32);
        let y1 = (self.y + self.h).ceil().min(h as f32);
        if x1 <= x0 || y1 <= y0 {
            None
        } else {
            Some((x0 as u32, y0 as u32, x1 as u32, y1 as u32))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iou_basics() {
        let a = FaceBox::new(0.0, 0.0, 10.0, 10.0, 1.0);
        assert!((a.iou(&a) - 1.0).abs() < 1e-6);
        assert_eq!(a.iou(&FaceBox::new(20.0, 20.0, 5.0, 5.0, 1.0)), 0.0);
        let b = FaceBox::new(5.0, 0.0, 10.0, 10.0, 1.0);
        assert!((a.iou(&b) - 50.0 / 150.0).abs() < 1e-6);
    }

    #[test]
    fn clip_and_pad() {
        let a = FaceBox::new(-5.0, -5.0, 20.0, 20.0, 1.0);
        assert_eq!(a.clip(10, 10), Some((0, 0, 10, 10)));
        assert_eq!(FaceBox::new(50.0, 50.0, 5.0, 5.0, 1.0).clip(10, 10), None);
        let p = FaceBox::new(10.0, 10.0, 10.0, 10.0, 1.0).padded(0.4);
        assert!((p.w - 14.0).abs() < 1e-5 && (p.cx() - 15.0).abs() < 1e-5);
    }
}
