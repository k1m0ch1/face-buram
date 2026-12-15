//! A tiny ONNX reader + CPU executor, just big enough for small conv detectors such as YuNet
//! (Conv incl. depthwise/pointwise, Relu, MaxPool, Resize(nearest), Add, Sigmoid, Transpose,
//! Reshape). No dependencies, pure Rust, wasm-safe. Unsupported ops fail loudly at load time.
//!
//! The model file is *not* embedded: the web UI downloads it on demand (after asking), the CLI
//! reads it from `--model`.

use std::collections::HashMap;

#[derive(Debug)]
pub struct OnnxError(pub String);

impl core::fmt::Display for OnnxError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "onnx: {}", self.0)
    }
}

impl std::error::Error for OnnxError {}

fn err<T>(s: impl Into<String>) -> Result<T, OnnxError> {
    Err(OnnxError(s.into()))
}

// ───────────────────────── protobuf wire reader ─────────────────────────

struct Pb<'a> {
    b: &'a [u8],
}

enum Val<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
    Fixed64,
}

impl<'a> Pb<'a> {
    fn varint(&mut self) -> Result<u64, OnnxError> {
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let (&byte, rest) = self.b.split_first().ok_or(OnnxError("truncated".into()))?;
            self.b = rest;
            v |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
            if shift > 63 {
                return err("varint too long");
            }
        }
    }

    fn next(&mut self) -> Result<Option<(u32, Val<'a>)>, OnnxError> {
        if self.b.is_empty() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = (key >> 3) as u32;
        let v = match key & 7 {
            0 => Val::Varint(self.varint()?),
            1 => {
                if self.b.len() < 8 {
                    return err("truncated");
                }
                self.b = &self.b[8..];
                Val::Fixed64
            }
            2 => {
                let n = self.varint()? as usize;
                if self.b.len() < n {
                    return err("truncated");
                }
                let (a, r) = self.b.split_at(n);
                self.b = r;
                Val::Bytes(a)
            }
            5 => {
                if self.b.len() < 4 {
                    return err("truncated");
                }
                let v = u32::from_le_bytes(self.b[..4].try_into().unwrap());
                self.b = &self.b[4..];
                Val::Fixed32(v)
            }
            t => return err(format!("unsupported wire type {t}")),
        };
        Ok(Some((field, v)))
    }
}

// ───────────────────────── model structures ─────────────────────────

#[derive(Clone, Debug)]
enum Attr {
    Int(i64),
    Ints(Vec<i64>),
    Str(String),
}

#[derive(Debug)]
struct Node {
    op: String,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    attrs: HashMap<String, Attr>,
}

impl Node {
    fn ints(&self, k: &str, default: &[i64]) -> Vec<i64> {
        match self.attrs.get(k) {
            Some(Attr::Ints(v)) => v.clone(),
            _ => default.to_vec(),
        }
    }
    fn int(&self, k: &str, default: i64) -> i64 {
        match self.attrs.get(k) {
            Some(Attr::Int(v)) => *v,
            _ => default,
        }
    }
    fn str(&self, k: &str) -> Option<&str> {
        match self.attrs.get(k) {
            Some(Attr::Str(s)) => Some(s),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
struct Tensor {
    shape: Vec<usize>,
    f: Vec<f32>,
    /// integer payload for shape tensors (Reshape targets) / Resize scales are floats.
    i: Vec<i64>,
}

#[derive(Default)]
struct Interner {
    names: Vec<String>,
    index: HashMap<String, usize>,
}

impl Interner {
    fn id(&mut self, n: &str) -> usize {
        if let Some(&i) = self.index.get(n) {
            return i;
        }
        self.names.push(n.to_string());
        self.index.insert(n.to_string(), self.names.len() - 1);
        self.names.len() - 1
    }
}

pub struct Model {
    names: Vec<String>,
    consts: HashMap<usize, Tensor>,
    nodes: Vec<Node>,
    input: usize,
    outputs: Vec<usize>,
    /// index of the last node that reads each tensor (for buffer recycling)
    last_use: Vec<usize>,
}

fn parse_tensor(b: &[u8]) -> Result<(String, Tensor), OnnxError> {
    let mut p = Pb { b };
    let (mut name, mut dims, mut dt) = (String::new(), Vec::new(), 1u64);
    let (mut raw, mut fl, mut i64s): (&[u8], Vec<f32>, Vec<i64>) = (&[], Vec::new(), Vec::new());
    while let Some((f, v)) = p.next()? {
        match (f, v) {
            (1, Val::Varint(d)) => dims.push(d as usize),
            (1, Val::Bytes(bs)) => {
                let mut q = Pb { b: bs };
                while !q.b.is_empty() {
                    dims.push(q.varint()? as usize);
                }
            }
            (2, Val::Varint(t)) => dt = t,
            (4, Val::Bytes(bs)) => fl.extend(
                bs.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap())),
            ),
            (4, Val::Fixed32(x)) => fl.push(f32::from_bits(x)),
            (7, Val::Bytes(bs)) => {
                let mut q = Pb { b: bs };
                while !q.b.is_empty() {
                    i64s.push(q.varint()? as i64);
                }
            }
            (7, Val::Varint(x)) => i64s.push(x as i64),
            (8, Val::Bytes(bs)) => name = String::from_utf8_lossy(bs).into_owned(),
            (9, Val::Bytes(bs)) => raw = bs,
            _ => {}
        }
    }
    let n: usize = dims
        .iter()
        .product::<usize>()
        .max(if dims.is_empty() { 1 } else { 0 });
    let mut t = Tensor {
        shape: dims,
        f: Vec::new(),
        i: Vec::new(),
    };
    match dt {
        1 => {
            t.f = if !raw.is_empty() {
                raw.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            } else {
                fl
            };
            if t.f.len() != n {
                return err(format!(
                    "tensor '{name}' has {} values, expected {n}",
                    t.f.len()
                ));
            }
        }
        7 => {
            t.i = if !raw.is_empty() {
                raw.chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            } else {
                i64s
            };
        }
        other => return err(format!("tensor '{name}': unsupported data type {other}")),
    }
    Ok((name, t))
}

fn parse_attr(b: &[u8]) -> Result<(String, Attr), OnnxError> {
    let mut p = Pb { b };
    let (mut name, mut ty) = (String::new(), 0u64);
    let (mut i, mut s, mut ints) = (0i64, String::new(), Vec::new());
    while let Some((fld, v)) = p.next()? {
        match (fld, v) {
            (1, Val::Bytes(bs)) => name = String::from_utf8_lossy(bs).into_owned(),
            (3, Val::Varint(x)) => i = x as i64,
            (4, Val::Bytes(bs)) => s = String::from_utf8_lossy(bs).into_owned(),
            (8, Val::Varint(x)) => ints.push(x as i64),
            (8, Val::Bytes(bs)) => {
                let mut q = Pb { b: bs };
                while !q.b.is_empty() {
                    ints.push(q.varint()? as i64);
                }
            }
            (20, Val::Varint(x)) => ty = x,
            _ => {}
        }
    }
    let a = match ty {
        2 => Attr::Int(i),
        3 => Attr::Str(s),
        7 => Attr::Ints(ints),
        _ => Attr::Int(0), // unused attribute kinds (tensors, graphs)
    };
    Ok((name, a))
}

impl Model {
    pub fn parse(bytes: &[u8]) -> Result<Self, OnnxError> {
        let mut p = Pb { b: bytes };
        let mut graph = None;
        while let Some((f, v)) = p.next()? {
            if let (7, Val::Bytes(g)) = (f, v) {
                graph = Some(g);
            }
        }
        let graph = graph.ok_or(OnnxError("no graph (not an ONNX file?)".into()))?;
        let mut it = Interner::default();
        let mut consts = HashMap::new();
        let mut raw_nodes: Vec<&[u8]> = Vec::new();
        let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
        let mut g = Pb { b: graph };
        while let Some((f, v)) = g.next()? {
            match (f, v) {
                (1, Val::Bytes(b)) => raw_nodes.push(b),
                (5, Val::Bytes(b)) => {
                    let (n, t) = parse_tensor(b)?;
                    let i = it.id(&n);
                    consts.insert(i, t);
                }
                (11, Val::Bytes(b)) | (12, Val::Bytes(b)) => {
                    let mut q = Pb { b };
                    let mut nm = String::new();
                    while let Some((f2, v2)) = q.next()? {
                        if let (1, Val::Bytes(s)) = (f2, v2) {
                            nm = String::from_utf8_lossy(s).into_owned();
                        }
                    }
                    if f == 11 {
                        inputs.push(nm);
                    } else {
                        outputs.push(nm);
                    }
                }
                _ => {}
            }
        }
        let mut nodes = Vec::new();
        for rb in raw_nodes {
            let mut q = Pb { b: rb };
            let (mut ins, mut outs, mut op, mut attrs) =
                (Vec::new(), Vec::new(), String::new(), HashMap::new());
            while let Some((f, v)) = q.next()? {
                match (f, v) {
                    (1, Val::Bytes(s)) => ins.push(it.id(&String::from_utf8_lossy(s))),
                    (2, Val::Bytes(s)) => outs.push(it.id(&String::from_utf8_lossy(s))),
                    (4, Val::Bytes(s)) => op = String::from_utf8_lossy(s).into_owned(),
                    (5, Val::Bytes(s)) => {
                        let (k, a) = parse_attr(s)?;
                        attrs.insert(k, a);
                    }
                    _ => {}
                }
            }
            const OK: &[&str] = &[
                "Conv",
                "Relu",
                "MaxPool",
                "Resize",
                "Add",
                "Sigmoid",
                "Transpose",
                "Reshape",
            ];
            if !OK.contains(&op.as_str()) {
                return err(format!("unsupported operator '{op}'"));
            }
            nodes.push(Node {
                op,
                inputs: ins,
                outputs: outs,
                attrs,
            });
        }
        let real_inputs: Vec<&String> = inputs
            .iter()
            .filter(|n| !it.index.get(*n).is_some_and(|i| consts.contains_key(i)))
            .collect();
        if real_inputs.len() != 1 {
            return err("expected exactly one graph input");
        }
        let input = it.id(real_inputs[0]);
        let outputs: Vec<usize> = outputs.iter().map(|n| it.id(n)).collect();
        let names = it.names;
        let mut last_use = vec![0usize; names.len()];
        for (ni, n) in nodes.iter().enumerate() {
            for &i in &n.inputs {
                last_use[i] = ni;
            }
        }
        for &o in &outputs {
            last_use[o] = usize::MAX;
        }
        Ok(Self {
            names,
            consts,
            nodes,
            input,
            outputs,
            last_use,
        })
    }

    pub fn output_names(&self) -> Vec<&str> {
        self.outputs
            .iter()
            .map(|&i| self.names[i].as_str())
            .collect()
    }
}

// ───────────────────────── executor ─────────────────────────

/// Reusable executor state: a pool of f32 buffers recycled between ops and between frames.
#[derive(Default)]
pub struct Runner {
    pool: Vec<Vec<f32>>,
}

pub struct Outputs {
    pub names: Vec<String>,
    pub data: Vec<(Vec<usize>, Vec<f32>)>,
}

impl Outputs {
    pub fn get(&self, name: &str) -> Option<&(Vec<usize>, Vec<f32>)> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| &self.data[i])
    }
}

type Live = HashMap<usize, (Vec<usize>, Vec<f32>)>;

impl Runner {
    fn take(&mut self, len: usize) -> Vec<f32> {
        // best fit: smallest pooled buffer with enough capacity
        let mut best: Option<usize> = None;
        for (i, b) in self.pool.iter().enumerate() {
            if b.capacity() >= len && best.map_or(true, |j| b.capacity() < self.pool[j].capacity())
            {
                best = Some(i);
            }
        }
        let mut v = best.map(|i| self.pool.swap_remove(i)).unwrap_or_default();
        v.clear();
        v.resize(len, 0.0);
        v
    }

    /// Return output buffers of a previous run to the pool.
    pub fn recycle(&mut self, o: Outputs) {
        for (_, b) in o.data {
            self.pool.push(b);
        }
    }

    /// Run the model on an NCHW f32 input.
    pub fn run(
        &mut self,
        m: &Model,
        shape: [usize; 4],
        input: &[f32],
    ) -> Result<Outputs, OnnxError> {
        let mut live: Live = HashMap::new();
        let mut buf = self.take(input.len());
        buf.copy_from_slice(input);
        live.insert(m.input, (shape.to_vec(), buf));
        for (ni, n) in m.nodes.iter().enumerate() {
            let out = self.exec(m, n, &live)?;
            live.insert(n.outputs[0], out);
            for &i in &n.inputs {
                if m.last_use[i] == ni {
                    if let Some((_, b)) = live.remove(&i) {
                        self.pool.push(b);
                    }
                }
            }
        }
        let mut res = Outputs {
            names: Vec::new(),
            data: Vec::new(),
        };
        for &o in &m.outputs {
            let t = live
                .remove(&o)
                .ok_or(OnnxError(format!("missing output {}", m.names[o])))?;
            res.names.push(m.names[o].clone());
            res.data.push(t);
        }
        for (_, (_, b)) in live {
            self.pool.push(b);
        }
        Ok(res)
    }

    fn exec(
        &mut self,
        m: &Model,
        n: &Node,
        live: &Live,
    ) -> Result<(Vec<usize>, Vec<f32>), OnnxError> {
        let act = |i: usize| -> Result<&(Vec<usize>, Vec<f32>), OnnxError> {
            live.get(&i)
                .ok_or(OnnxError(format!("tensor {} not computed", m.names[i])))
        };
        let cst = |i: usize| -> Result<&Tensor, OnnxError> {
            m.consts
                .get(&i)
                .ok_or(OnnxError(format!("{} is not a constant", m.names[i])))
        };
        match n.op.as_str() {
            "Conv" => {
                let (shape, x) = act(n.inputs[0])?;
                let w = cst(n.inputs[1])?;
                let bias = n.inputs.get(2).map(|&b| cst(b)).transpose()?;
                self.conv(n, shape, x, w, bias)
            }
            "Relu" | "Sigmoid" => {
                let (shape, x) = act(n.inputs[0])?;
                let mut o = self.take(x.len());
                if n.op == "Relu" {
                    for (d, s) in o.iter_mut().zip(x) {
                        *d = s.max(0.0);
                    }
                } else {
                    for (d, s) in o.iter_mut().zip(x) {
                        *d = 1.0 / (1.0 + (-s).exp());
                    }
                }
                Ok((shape.clone(), o))
            }
            "Add" => {
                let (sa, a) = act(n.inputs[0])?;
                let (sb, b) = act(n.inputs[1])?;
                if sa != sb {
                    return err("Add: broadcasting is not supported");
                }
                let mut o = self.take(a.len());
                for ((d, x), y) in o.iter_mut().zip(a).zip(b) {
                    *d = x + y;
                }
                Ok((sa.clone(), o))
            }
            "MaxPool" => {
                let (s, x) = act(n.inputs[0])?;
                let k = n.ints("kernel_shape", &[2, 2]);
                let st = n.ints("strides", &[1, 1]);
                if n.ints("pads", &[0, 0, 0, 0]).iter().any(|&p| p != 0)
                    || k[0] != st[0]
                    || k[1] != st[1]
                {
                    return err("MaxPool: only unpadded, non-overlapping windows are supported");
                }
                let (kh, kw) = (k[0] as usize, k[1] as usize);
                let (c, h, w) = (s[1], s[2], s[3]);
                let (oh, ow) = (h / kh, w / kw);
                let mut o = self.take(c * oh * ow);
                for ch in 0..c {
                    for y in 0..oh {
                        for xx in 0..ow {
                            let mut mx = f32::NEG_INFINITY;
                            for dy in 0..kh {
                                for dx in 0..kw {
                                    mx = mx.max(x[ch * h * w + (y * kh + dy) * w + xx * kw + dx]);
                                }
                            }
                            o[ch * oh * ow + y * ow + xx] = mx;
                        }
                    }
                }
                Ok((vec![1, c, oh, ow], o))
            }
            "Resize" => {
                let (s, x) = act(n.inputs[0])?;
                if n.str("mode") != Some("nearest") {
                    return err("Resize: only nearest mode is supported");
                }
                // inputs: X, roi, scales (or sizes)
                let scales = n.inputs.get(2).map(|&i| cst(i)).transpose()?;
                let (c, h, w) = (s[1], s[2], s[3]);
                let (oh, ow) = match scales {
                    Some(t) if t.f.len() == 4 => {
                        ((h as f32 * t.f[2]) as usize, (w as f32 * t.f[3]) as usize)
                    }
                    _ => match n.inputs.get(3).map(|&i| cst(i)).transpose()? {
                        Some(t) if t.i.len() == 4 => (t.i[2] as usize, t.i[3] as usize),
                        _ => return err("Resize: need scales or sizes"),
                    },
                };
                let mut o = self.take(c * oh * ow);
                for ch in 0..c {
                    for y in 0..oh {
                        let sy = (y * h / oh).min(h - 1); // asymmetric + floor
                        for xx in 0..ow {
                            let sx = (xx * w / ow).min(w - 1);
                            o[ch * oh * ow + y * ow + xx] = x[ch * h * w + sy * w + sx];
                        }
                    }
                }
                Ok((vec![1, c, oh, ow], o))
            }
            "Transpose" => {
                let (s, x) = act(n.inputs[0])?;
                if n.ints("perm", &[]) != [0, 2, 3, 1] {
                    return err("Transpose: only NCHW→NHWC is supported");
                }
                let (c, h, w) = (s[1], s[2], s[3]);
                let mut o = self.take(x.len());
                for ch in 0..c {
                    for p in 0..h * w {
                        o[p * c + ch] = x[ch * h * w + p];
                    }
                }
                Ok((vec![1, h, w, c], o))
            }
            "Reshape" => {
                let (s, x) = act(n.inputs[0])?;
                let target = cst(n.inputs[1])?;
                let total: usize = s.iter().product();
                let known: i64 = target.i.iter().filter(|&&d| d > 0).product();
                let shape: Vec<usize> = target
                    .i
                    .iter()
                    .map(|&d| {
                        if d == -1 {
                            total / known.max(1) as usize
                        } else {
                            d as usize
                        }
                    })
                    .collect();
                if shape.iter().product::<usize>() != total {
                    return err("Reshape: size mismatch");
                }
                let mut o = self.take(x.len());
                o.copy_from_slice(x);
                Ok((shape, o))
            }
            op => err(format!("unsupported operator '{op}'")),
        }
    }

    fn conv(
        &mut self,
        n: &Node,
        s: &[usize],
        x: &[f32],
        w: &Tensor,
        bias: Option<&Tensor>,
    ) -> Result<(Vec<usize>, Vec<f32>), OnnxError> {
        if n.ints("dilations", &[1, 1]) != [1, 1] {
            return err("Conv: dilation is not supported");
        }
        let group = n.int("group", 1) as usize;
        let (cin, h, wd) = (s[1], s[2], s[3]);
        let (cout, cpg, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
        let st = n.ints("strides", &[1, 1]);
        let pads = n.ints("pads", &[0, 0, 0, 0]);
        let (sh, sw) = (st[0] as usize, st[1] as usize);
        let (pt, pl) = (pads[0] as usize, pads[1] as usize);
        let oh = (h + pads[0] as usize + pads[2] as usize - kh) / sh + 1;
        let ow = (wd + pl + pads[3] as usize - kw) / sw + 1;
        if cpg * group != cin || cout % group != 0 {
            return err("Conv: channel/group mismatch");
        }
        let mut o = self.take(cout * oh * ow);
        if let Some(b) = bias {
            for oc in 0..cout {
                o[oc * oh * ow..(oc + 1) * oh * ow].fill(b.f[oc]);
            }
        }
        let wv = &w.f;
        if kh == 1 && kw == 1 && sh == 1 && sw == 1 && group == 1 {
            // pointwise: out[oc,:] += w[oc,ic] * in[ic,:]  (contiguous inner loop → SIMD)
            let plane = h * wd;
            for oc in 0..cout {
                let dst = &mut o[oc * plane..(oc + 1) * plane];
                for ic in 0..cin {
                    let wgt = wv[oc * cin + ic];
                    for (d, s) in dst.iter_mut().zip(&x[ic * plane..(ic + 1) * plane]) {
                        *d += wgt * s;
                    }
                }
            }
        } else if group == cin && cin == cout && cpg == 1 {
            // depthwise
            for c in 0..cout {
                let src = &x[c * h * wd..(c + 1) * h * wd];
                let dst = &mut o[c * oh * ow..(c + 1) * oh * ow];
                for ky in 0..kh {
                    for kx in 0..kw {
                        let wgt = wv[c * kh * kw + ky * kw + kx];
                        for oy in 0..oh {
                            let iy = (oy * sh + ky) as isize - pt as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let row = &src[iy as usize * wd..(iy as usize + 1) * wd];
                            let drow = &mut dst[oy * ow..(oy + 1) * ow];
                            if sw == 1 {
                                // valid ox range so that 0 <= ox + kx - pl < wd
                                let lo = pl.saturating_sub(kx);
                                let hi = (wd + pl).saturating_sub(kx).min(ow);
                                if lo < hi {
                                    let off = lo + kx - pl;
                                    for (d, s) in
                                        drow[lo..hi].iter_mut().zip(&row[off..off + (hi - lo)])
                                    {
                                        *d += wgt * s;
                                    }
                                }
                            } else {
                                for (ox, d) in drow.iter_mut().enumerate() {
                                    let ix = (ox * sw + kx) as isize - pl as isize;
                                    if ix >= 0 && (ix as usize) < wd {
                                        *d += wgt * row[ix as usize];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // generic (used for the 3→16 stem)
            let ocg = cout / group;
            for oc in 0..cout {
                let g = oc / ocg;
                for ic in 0..cpg {
                    let c = g * cpg + ic;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let wgt = wv[((oc * cpg + ic) * kh + ky) * kw + kx];
                            for oy in 0..oh {
                                let iy = (oy * sh + ky) as isize - pt as isize;
                                if iy < 0 || iy >= h as isize {
                                    continue;
                                }
                                for ox in 0..ow {
                                    let ix = (ox * sw + kx) as isize - pl as isize;
                                    if ix >= 0 && (ix as usize) < wd {
                                        o[oc * oh * ow + oy * ow + ox] +=
                                            wgt * x[c * h * wd + iy as usize * wd + ix as usize];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok((vec![1, cout, oh, ow], o))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }
    fn field_bytes(f: u32, data: &[u8], out: &mut Vec<u8>) {
        varint(((f as u64) << 3) | 2, out);
        varint(data.len() as u64, out);
        out.extend_from_slice(data);
    }
    fn field_varint(f: u32, v: u64, out: &mut Vec<u8>) {
        varint((f as u64) << 3, out);
        varint(v, out);
    }
    fn tensor(name: &str, dims: &[u64], f: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        for d in dims {
            field_varint(1, *d, &mut t);
        }
        field_varint(2, 1, &mut t);
        field_bytes(8, name.as_bytes(), &mut t);
        let raw: Vec<u8> = f.iter().flat_map(|x| x.to_le_bytes()).collect();
        field_bytes(9, &raw, &mut t);
        t
    }
    fn node(op: &str, ins: &[&str], outs: &[&str]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in ins {
            field_bytes(1, i.as_bytes(), &mut n);
        }
        for o in outs {
            field_bytes(2, o.as_bytes(), &mut n);
        }
        field_bytes(4, op.as_bytes(), &mut n);
        n
    }

    /// 1×1 conv (2→1 channels, weights [1,2], bias 0.5) followed by Relu, built by hand.
    #[test]
    fn tiny_graph_runs() {
        let mut g = Vec::new();
        let mut cn = node("Conv", &["x", "w", "b"], &["y"]);
        // attribute kernel_shape=[1,1] (type 7 = ints)
        let mut a = Vec::new();
        field_bytes(1, b"kernel_shape", &mut a);
        field_varint(8, 1, &mut a);
        field_varint(8, 1, &mut a);
        field_varint(20, 7, &mut a);
        field_bytes(5, &a, &mut cn);
        field_bytes(1, &cn, &mut g);
        field_bytes(1, &node("Relu", &["y"], &["z"]), &mut g);
        field_bytes(5, &tensor("w", &[1, 2, 1, 1], &[1.0, -2.0]), &mut g);
        field_bytes(5, &tensor("b", &[1], &[0.5]), &mut g);
        let mut inp = Vec::new();
        field_bytes(1, b"x", &mut inp);
        field_bytes(11, &inp, &mut g);
        let mut outp = Vec::new();
        field_bytes(1, b"z", &mut outp);
        field_bytes(12, &outp, &mut g);
        let mut model = Vec::new();
        field_bytes(7, &g, &mut model);

        let m = Model::parse(&model).unwrap();
        assert_eq!(m.output_names(), ["z"]);
        let mut r = Runner::default();
        // channel0 = [3, 0], channel1 = [1, 1]  → 3-2+.5=1.5 ; 0-2+.5=-1.5→relu 0
        let out = r.run(&m, [1, 2, 1, 2], &[3.0, 0.0, 1.0, 1.0]).unwrap();
        assert_eq!(out.get("z").unwrap().1, vec![1.5, 0.0]);
    }

    #[test]
    fn rejects_garbage_and_unknown_ops() {
        assert!(Model::parse(&[0xff, 0xff, 0xff]).is_err());
        assert!(Model::parse(b"not an onnx file at all").is_err());
        let mut g = Vec::new();
        field_bytes(1, &node("LSTM", &["x"], &["y"]), &mut g);
        let mut model = Vec::new();
        field_bytes(7, &g, &mut model);
        assert!(matches!(Model::parse(&model), Err(e) if e.0.contains("LSTM")));
    }
}
