//! Neural CW decoder: runs a network trained by `train/train_cw.py`.
//!
//! Input: per analysis frame the complex values of the three FFT bins around
//! a station, divided by the noise amplitude (the same values `skimmer
//! dataset` writes). Output: characters, decoded with greedy CTC.
//!
//! The network (weights in a `.cwnn` file): preprocessing to 9 channels,
//! two strided convolutions (stride 4 in total), dilated depthwise-separable
//! residual blocks and a 1×1 output layer. Batch norms are folded into the
//! convolutions by the exporter. The file carries a test vector that is
//! checked when the model is loaded.

use anyhow::{bail, Context, Result};
use num_complex::Complex32;
use std::path::Path;
use crossbeam_channel::{Receiver, Sender};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

struct Block {
    d: usize,
    dw: Vec<f32>, // [c][5]
    dw_b: Vec<f32>,
    pw: Vec<f32>, // [c][c]
    pw_b: Vec<f32>,
}

pub struct Model {
    /// Hash of the model file.
    pub id: u64,
    c: usize,
    vocab: Vec<char>,
    decim: usize,
    s1: Vec<f32>, // [c][9][7]
    s1_b: Vec<f32>,
    s2: Vec<f32>, // [c][c][5]
    s2_b: Vec<f32>,
    blocks: Vec<Block>,
    head: Vec<f32>, // [v][c]
    head_b: Vec<f32>,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Model {{ channels: {}, blocks: {} }}", self.c, self.blocks.len())
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes(&mut self, n: usize) -> Result<&[u8]> {
        if self.0.len() < n {
            bail!("file too short");
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()) as usize)
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        Ok(self.bytes(n * 4)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }
    fn tensor(&mut self, n: usize) -> Result<Vec<f32>> {
        let got = self.u32()?;
        if got != n {
            bail!("tensor has {got} values, expected {n}");
        }
        self.f32s(n)
    }
}

#[inline(always)]
fn gelu(x: f32) -> f32 {
    const K: f32 = 0.797_884_6; // sqrt(2/pi)
    0.5 * x * (1.0 + tanh_fast(K * (x + 0.044_715 * x * x * x)))
}

/// tanh by a [7/6] Padé approximant, clamped to ±1 where it reaches 1
/// (|y| ≥ 4.97). Error below 1e-7 for |y| < 2 and below 1e-4 elsewhere.
/// No branches or libm calls, so loops over it vectorize; `f32::tanh`
/// took 40% of the network's time.
#[inline(always)]
fn tanh_fast(y: f32) -> f32 {
    let y = y.clamp(-4.97, 4.97);
    let y2 = y * y;
    let p = y * (135_135.0 + y2 * (17_325.0 + y2 * (378.0 + y2)));
    let q = 135_135.0 + y2 * (62_370.0 + y2 * (3_150.0 + y2 * 28.0));
    (p / q).clamp(-1.0, 1.0)
}

/// Output frames for `t` input frames.
pub fn out_len(t: usize) -> usize {
    t.div_ceil(2).div_ceil(2)
}

/// 1×1 convolution z [c][t] = w [c][c] · y [c][t] + b. Four output rows at
/// a time, in column strips that stay in L1, so each input value loaded is
/// used four times.
#[inline(always)]
fn pointwise(y: &[f32], z: &mut [f32], w: &[f32], b: &[f32], c: usize, t: usize) {
    const STRIP: usize = 256;
    let mut s0 = 0;
    while s0 < t {
        let n = STRIP.min(t - s0);
        let mut o = 0;
        while o + 4 <= c {
            let mut acc = [[0.0f32; STRIP]; 4];
            for (r, a) in acc.iter_mut().enumerate() {
                a[..n].iter_mut().for_each(|v| *v = b[o + r]);
            }
            for i in 0..c {
                let src = &y[i * t + s0..][..n];
                let (w0, w1, w2, w3) = (w[o * c + i], w[(o + 1) * c + i], w[(o + 2) * c + i], w[(o + 3) * c + i]);
                let [a0, a1, a2, a3] = &mut acc;
                for k in 0..n {
                    let s = src[k];
                    a0[k] += w0 * s;
                    a1[k] += w1 * s;
                    a2[k] += w2 * s;
                    a3[k] += w3 * s;
                }
            }
            for (r, a) in acc.iter().enumerate() {
                z[(o + r) * t + s0..][..n].copy_from_slice(&a[..n]);
            }
            o += 4;
        }
        for o in o..c {
            let row = &mut z[o * t + s0..][..n];
            row.iter_mut().for_each(|v| *v = b[o]);
            for i in 0..c {
                let wv = w[o * c + i];
                for (r, s) in row.iter_mut().zip(&y[i * t + s0..][..n]) {
                    *r += wv * s;
                }
            }
        }
        s0 += n;
    }
}

/// Strided convolution, channels-major: x [cin][t_in] -> [cout][t_out].
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn conv(x: &[f32], cin: usize, t_in: usize, w: &[f32], b: &[f32], cout: usize, k: usize, stride: usize, pad: usize) -> (Vec<f32>, usize) {
    let t_out = (t_in + 2 * pad - k) / stride + 1;
    // shifted, strided copies of the input, one per tap, so the inner loop is contiguous
    let mut taps = vec![0.0f32; k * cin * t_out];
    for j in 0..k {
        for i in 0..cin {
            let dst = &mut taps[(j * cin + i) * t_out..][..t_out];
            let src = &x[i * t_in..][..t_in];
            for (t, d) in dst.iter_mut().enumerate() {
                let p = (t * stride + j) as isize - pad as isize;
                if p >= 0 && (p as usize) < t_in {
                    *d = src[p as usize];
                }
            }
        }
    }
    let mut y = vec![0.0f32; cout * t_out];
    for o in 0..cout {
        let row = &mut y[o * t_out..][..t_out];
        row.iter_mut().for_each(|v| *v = b[o]);
        for i in 0..cin {
            for j in 0..k {
                let wv = w[(o * cin + i) * k + j];
                let src = &taps[(j * cin + i) * t_out..][..t_out];
                for (r, s) in row.iter_mut().zip(src) {
                    *r += wv * s;
                }
            }
        }
    }
    (y, t_out)
}

impl Model {
    pub fn load(path: &Path) -> Result<Model> {
        let buf = std::fs::read(path).with_context(|| path.display().to_string())?;
        Self::parse(&buf).with_context(|| path.display().to_string())
    }

    fn parse(buf: &[u8]) -> Result<Model> {
        let mut r = Reader(buf);
        if r.bytes(4)? != b"CWNN" {
            bail!("not a .cwnn model");
        }
        if r.u32()? != 1 {
            bail!("unsupported model version");
        }
        let c = r.u32()?;
        let nb = r.u32()?;
        if c == 0 || c > 1024 || nb > 64 {
            bail!("implausible model size");
        }
        let dil: Vec<usize> = (0..nb).map(|_| r.u32()).collect::<Result<_>>()?;
        let vl = r.u32()?;
        let vocab: Vec<char> = std::str::from_utf8(r.bytes(vl)?)?.chars().collect();
        let v = vocab.len() + 1;
        let decim = r.u32()?;
        if decim != 4 {
            bail!("unsupported decimation {decim}");
        }
        let nt = r.u32()?;
        if nt != 4 + 4 * nb + 2 {
            bail!("unexpected tensor count {nt}");
        }
        let s1 = r.tensor(c * 9 * 7)?;
        let s1_b = r.tensor(c)?;
        let s2 = r.tensor(c * c * 5)?;
        let s2_b = r.tensor(c)?;
        let mut blocks = Vec::new();
        for &d in &dil {
            blocks.push(Block {
                d,
                dw: r.tensor(c * 5)?,
                dw_b: r.tensor(c)?,
                pw: r.tensor(c * c)?,
                pw_b: r.tensor(c)?,
            });
        }
        let head = r.tensor(v * c)?;
        let head_b = r.tensor(v)?;
        let id = buf.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
        let m = Model { id, c, vocab, decim, s1, s1_b, s2, s2_b, blocks, head, head_b };

        // test vector from the exporter
        let t = r.u32()?;
        let x: Vec<[f32; 6]> = r.f32s(t * 6)?.as_chunks::<6>().0.to_vec();
        let (to, vv) = (r.u32()?, r.u32()?);
        let want = r.f32s(to * vv)?;
        let got = m.forward(&x);
        if got.len() != to || vv != v {
            bail!("test vector shape mismatch");
        }
        let mut worst = 0.0f32;
        for (g, w) in got.iter().flatten().zip(&want) {
            worst = worst.max((g - w).abs() / (1.0 + w.abs()));
        }
        if worst > 1e-3 {
            bail!("test vector mismatch ({worst:.2e}): file and program disagree");
        }
        Ok(m)
    }

    pub fn classes(&self) -> usize {
        self.vocab.len() + 1
    }

    /// Logits, one row of `classes()` values per output frame.
    pub fn best_path(&self, x: &[[f32; 6]]) -> Best {
        self.forward(x)
            .iter()
            .map(|row| {
                let b = self.best(row);
                (b as u8, 1.0 / row.iter().map(|&v| (v - row[b]).exp()).sum::<f32>())
            })
            .collect()
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    /// A small network with made-up weights.
    #[cfg(test)]
    pub fn toy() -> Model {
        let (c, vocab) = (4, vec!['A', 'B', 'C']);
        let w = |n: usize, k: usize| (0..n).map(|i| ((i * 29 + k) % 17) as f32 / 17.0 - 0.45).collect::<Vec<f32>>();
        Model {
            id: 42, c, decim: 4, s1: w(c * 63, 1), s1_b: w(c, 2), s2: w(c * c * 5, 3), s2_b: w(c, 4),
            blocks: Vec::new(), head: w(4 * c, 5), head_b: w(4, 6), vocab,
        }
    }

    pub fn forward(&self, x: &[[f32; 6]]) -> Vec<Vec<f32>> {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2 (checked above).
            return unsafe { self.forward_avx2(x) };
        }
        self.forward_impl(x)
    }

    /// `forward_impl` compiled for AVX2 (8 floats per instruction instead
    /// of 4); `conv` and `gelu` are inlined into it, so they get it too.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn forward_avx2(&self, x: &[[f32; 6]]) -> Vec<Vec<f32>> {
        self.forward_impl(x)
    }

    #[inline(always)]
    fn forward_impl(&self, x: &[[f32; 6]]) -> Vec<Vec<f32>> {
        let t = x.len();
        if t == 0 {
            return Vec::new();
        }
        let c = self.c;
        // preprocessing (train_cw.py: preprocess)
        let mut p = vec![0.0f32; 9 * t];
        for (k, f) in x.iter().enumerate() {
            for b in 0..3 {
                let (re, im) = (f[2 * b], f[2 * b + 1]);
                let pw = re * re + im * im;
                let s = 1.0 / (1.0 + pw / 25.0).sqrt();
                p[(2 * b) * t + k] = re * s;
                p[(2 * b + 1) * t + k] = im * s;
                p[(6 + b) * t + k] = pw.ln_1p();
            }
        }
        let (mut h, t1) = conv(&p, 9, t, &self.s1, &self.s1_b, c, 7, 2, 3);
        h.iter_mut().for_each(|v| *v = gelu(*v));
        let (mut h, t2) = conv(&h, c, t1, &self.s2, &self.s2_b, c, 5, 2, 2);
        h.iter_mut().for_each(|v| *v = gelu(*v));
        let mut y = vec![0.0f32; c * t2];
        let mut z = vec![0.0f32; c * t2];
        for blk in &self.blocks {
            // depthwise, dilated, k = 5
            for ch in 0..c {
                let src = &h[ch * t2..][..t2];
                let dst = &mut y[ch * t2..][..t2];
                let w = &blk.dw[ch * 5..][..5];
                dst.iter_mut().for_each(|v| *v = blk.dw_b[ch]);
                for (j, &wv) in w.iter().enumerate() {
                    // dst[t] += wv * src[t + off] where both indices are in 0..t2
                    let off = (j as isize - 2) * blk.d as isize;
                    let len = t2 as isize - off.abs();
                    if len > 0 {
                        let (a, lo) = (off.max(0) as usize, (-off).max(0) as usize);
                        let len = len as usize;
                        for (d, s) in dst[lo..lo + len].iter_mut().zip(&src[a..a + len]) {
                            *d += wv * s;
                        }
                    }
                }
                dst.iter_mut().for_each(|v| *v = gelu(*v));
            }
            // pointwise
            pointwise(&y, &mut z, &blk.pw, &blk.pw_b, c, t2);
            for (hv, zv) in h.iter_mut().zip(&z) {
                *hv += gelu(*zv);
            }
        }
        let v = self.classes();
        let mut out = vec![vec![0.0f32; v]; t2];
        for k in 0..v {
            let w = &self.head[k * c..][..c];
            for (tt, row) in out.iter_mut().enumerate() {
                let mut acc = self.head_b[k];
                for i in 0..c {
                    acc += w[i] * h[i * t2 + tt];
                }
                row[k] = acc;
            }
        }
        out
    }

    fn best(&self, row: &[f32]) -> usize {
        let mut b = 0;
        for (k, &v) in row.iter().enumerate() {
            if v > row[b] {
                b = k;
            }
        }
        b
    }
}

/// Greedy CTC over logits, continuing from the previous class `prev`.
/// Each character comes with its confidence: the highest probability the
/// network gave it over the frames where it is the best class.
fn ctc_greedy(m: &Model, best: &[(u8, f32)], prev: &mut usize, out: &mut Vec<(char, f32)>) {
    let mut in_run = false;
    for &(b, p) in best {
        let b = b as usize;
        if b != 0 {
            if b != *prev {
                out.push((m.vocab[b - 1], p));
                in_run = true;
            } else if in_run && let Some(last) = out.last_mut() {
                last.1 = last.1.max(p);
            }
        } else {
            in_run = false;
        }
        *prev = b;
    }
}

/// Input frames per decoding step and context on each side (multiples of 4).
const HOP: usize = 1536; // about 4 s
const CTX: usize = 576; // about 1.5 s

pub static STEPS_RUN: AtomicUsize = AtomicUsize::new(0);
pub static STEPS_SKIPPED: AtomicUsize = AtomicUsize::new(0);
/// Steps not run because the network was behind the radio (`LIVE`).
pub static STEPS_SHED: AtomicUsize = AtomicUsize::new(0);
/// Steps computed on another computer (`nnremote`).
pub static STEPS_REMOTE: AtomicUsize = AtomicUsize::new(0);
/// Input in real time: a network slower than the input must not hold up the
/// analyzer (samples would be lost, for the classic decoder too), so steps
/// are left out when more than `SHED_JOBS` per worker are waiting, and one
/// CPU thread is left to the rest of the program.
pub static LIVE: AtomicBool = AtomicBool::new(false);
const SHED_JOBS: usize = 4;

fn workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(2, |n| n.get());
        if LIVE.load(Ordering::Relaxed) { (n - 1).max(1) } else { n }
    })
}

/// Whether a step must be left out with `waiting` jobs in the queue.
fn behind(live: bool, waiting: usize, workers: usize) -> bool {
    live && waiting > SHED_JOBS * workers
}

/// True if the window holds more frames clearly above the noise (6 dB in
/// any of the three bins) than noise alone would give. Inputs are divided
/// by the noise amplitude, so noise power is about 1 and exceeds 4 in
/// about 5% of frames (three bins); a keyed signal of a few dB adds
/// hundreds of such frames per second.
fn has_signal(win: &[[f32; 6]]) -> bool {
    let hi = win
        .iter()
        .filter(|f| (0..3).any(|b| f[2 * b] * f[2 * b] + f[2 * b + 1] * f[2 * b + 1] > 4.0))
        .count() as f32;
    let expect = 0.055 * win.len() as f32;
    hi > expect + 4.0 * expect.sqrt() + 20.0
}

/// The best class of every output frame, with its probability.
pub type Best = Vec<(u8, f32)>;

/// A window for the worker pool and what to do with the result.
pub struct Job {
    pub m: Arc<Model>,
    pub win: Vec<[f32; 6]>,
    pub done: Box<dyn FnOnce(Best) + Send>,
}

/// Jobs waiting for a worker thread or for another computer (`nnremote`).
pub fn queue() -> &'static (Sender<Job>, Receiver<Job>) {
    static Q: OnceLock<(Sender<Job>, Receiver<Job>)> = OnceLock::new();
    Q.get_or_init(|| {
        let q = crossbeam_channel::unbounded::<Job>();
        start_workers(&q.1);
        q
    })
}

/// Worker threads shared by all channels (see `workers`), so the
/// network runs on every core while the analyzer thread goes on.
fn start_workers(rx: &Receiver<Job>) {
    for i in 0..workers() {
        let rx = rx.clone();
        std::thread::Builder::new()
            .name(format!("nn-{i}"))
            .spawn(move || {
                for job in rx {
                    (job.done)(job.m.best_path(&job.win));
                }
            })
            .expect("spawn neural worker");
    }
}

/// A decoding step submitted but not yet turned into text, in order.
enum Pending {
    /// Noise only: no network run, ends a word.
    Quiet,
    /// Output frames `first..last` of the result that `rx` will deliver.
    Running { first: usize, last: usize, rx: Receiver<Best> },
}

/// Decodes one channel as frames arrive, in steps of about 4 s. The network
/// runs in the worker pool; text appears when its result is collected (a
/// fraction of a second later), always in order.
pub struct Stream {
    frames: Vec<[f32; 6]>,
    /// Absolute index of `frames[0]`.
    base: usize,
    /// Next input frame whose output has not been submitted (multiple of 4).
    next: usize,
    pending: VecDeque<Pending>,
    prev: usize,
    new_text: String,
    /// Confidence of each character of `new_text`.
    new_conf: Vec<f32>,
    /// Decoded text (bounded).
    pub text: String,
}

const MAX_TEXT: usize = 4000;
/// Steps a channel may have in the pool. When the network is slower than
/// the input (decoding a file), the analyzer waits instead of queueing
/// without bound.
const MAX_PENDING: usize = 2;

impl Stream {
    pub fn new() -> Self {
        Stream {
            frames: Vec::new(),
            base: 0,
            next: 0,
            pending: VecDeque::new(),
            prev: 0,
            new_text: String::new(),
            new_conf: Vec::new(),
            text: String::new(),
        }
    }

    /// Adds one frame: bins `b-1, b, b+1` divided by the noise amplitude.
    pub fn push(&mut self, m: &Arc<Model>, v: [Complex32; 3]) {
        self.frames.push([v[0].re, v[0].im, v[1].re, v[1].im, v[2].re, v[2].im]);
        if self.base + self.frames.len() >= self.next + HOP + CTX {
            self.submit(m, self.next + HOP);
        }
        self.collect(m, MAX_PENDING);
    }

    /// Decodes everything received so far and waits for it.
    pub fn finish(&mut self, m: &Arc<Model>) {
        let end = (self.base + self.frames.len()).div_ceil(m.decim) * m.decim;
        if end > self.next {
            self.submit(m, end);
        }
        self.collect(m, 0);
    }

    /// Waits for the steps already submitted (before the channel goes away).
    pub fn flush(&mut self, m: &Model) {
        self.collect(m, 0);
    }

    /// Queue the output for input frames `next..until`.
    fn submit(&mut self, m: &Arc<Model>, until: usize) {
        let ws = self.next.saturating_sub(CTX).max(self.base);
        let we = (until + CTX).min(self.base + self.frames.len());
        let win = &self.frames[ws - self.base..we - self.base];
        let signal = has_signal(win);
        if signal && behind(LIVE.load(Ordering::Relaxed), queue().1.len(), workers()) {
            if STEPS_SHED.fetch_add(1, Ordering::Relaxed).is_multiple_of(200) {
                eprintln!("The neural decoder is behind: {} steps left out so far", STEPS_SHED.load(Ordering::Relaxed));
            }
            self.pending.push_back(Pending::Quiet);
        } else if signal {
            STEPS_RUN.fetch_add(1, Ordering::Relaxed);
            let (reply, rx) = crossbeam_channel::bounded(1);
            let done = Box::new(move |b| drop(reply.send(b)));
            let job = Job { m: m.clone(), win: win.to_vec(), done };
            let first = (self.next - ws) / m.decim;
            let last = (until - ws) / m.decim;
            if queue().0.send(job).is_ok() {
                self.pending.push_back(Pending::Running { first, last, rx });
            }
        } else {
            // Noise only: the network would output blanks. Skipping it
            // saves the work on channels that went quiet.
            STEPS_SKIPPED.fetch_add(1, Ordering::Relaxed);
            self.pending.push_back(Pending::Quiet);
        }
        self.next = until;
        let keep_from = self.next.saturating_sub(CTX).max(self.base);
        self.frames.drain(..keep_from - self.base);
        self.base = keep_from;
    }

    /// Turn finished steps into text, in order, waiting while more than
    /// `max_left` are pending.
    fn collect(&mut self, m: &Model, max_left: usize) {
        while let Some(p) = self.pending.front() {
            let wait = self.pending.len() > max_left;
            let mut text = Vec::new();
            match p {
                Pending::Quiet => {
                    self.prev = 0;
                    text.push((' ', 1.0));
                }
                Pending::Running { first, last, rx } => {
                    let best = if wait { rx.recv().ok() } else {
                        match rx.try_recv() {
                            Ok(l) => Some(l),
                            Err(crossbeam_channel::TryRecvError::Empty) => return,
                            Err(_) => None,
                        }
                    };
                    if let Some(best) = best {
                        let last = (*last).min(best.len());
                        if *first < last {
                            ctc_greedy(m, &best[*first..last], &mut self.prev, &mut text);
                        }
                    }
                }
            }
            self.pending.pop_front();
            self.append(&text);
        }
    }

    fn append(&mut self, text: &[(char, f32)]) {
        for &(ch, p) in text {
            if ch == ' ' && (self.text.is_empty() || self.text.ends_with(' ')) {
                continue;
            }
            self.new_text.push(ch);
            self.new_conf.push(p);
            self.text.push(ch);
        }
        if self.text.len() > MAX_TEXT {
            let mut cut = self.text.len() - MAX_TEXT / 2;
            while !self.text.is_char_boundary(cut) {
                cut += 1;
            }
            self.text.drain(..cut);
        }
    }

    /// New text and the confidence of each of its characters (1 for spaces).
    pub fn take_new_conf(&mut self) -> (String, Vec<f32>) {
        (std::mem::take(&mut self.new_text), std::mem::take(&mut self.new_conf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sheds_only_live_and_behind() {
        assert!(!behind(false, 10_000, 4));
        assert!(!behind(true, 16, 4));
        assert!(behind(true, 17, 4));
    }

    #[test]
    fn lengths() {
        assert_eq!(out_len(403), 101);
        assert_eq!(out_len(4), 1);
        assert_eq!(out_len(5), 2);
        assert_eq!(out_len(8), 2);
    }

    #[test]
    fn pointwise_matches_definition() {
        let (c, t) = (6, 300);
        let y: Vec<f32> = (0..c * t).map(|i| ((i * 37) % 11) as f32 - 5.0).collect();
        let w: Vec<f32> = (0..c * c).map(|i| ((i * 13) % 7) as f32 * 0.25 - 0.5).collect();
        let b: Vec<f32> = (0..c).map(|i| i as f32).collect();
        let mut z = vec![0.0; c * t];
        pointwise(&y, &mut z, &w, &b, c, t);
        for o in 0..c {
            for k in 0..t {
                let want: f32 = b[o] + (0..c).map(|i| w[o * c + i] * y[i * t + k]).sum::<f32>();
                assert!((z[o * t + k] - want).abs() < 1e-4, "o={o} k={k}");
            }
        }
    }

    #[test]
    fn conv_matches_definition() {
        // 1 input channel, 1 output, k = 3, stride 2, pad 1
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let (y, t) = conv(&x, 1, 5, &[1.0, 10.0, 100.0], &[0.5], 1, 3, 2, 1);
        assert_eq!(t, 3);
        // y[t] = 0.5 + x[2t-1] + 10 x[2t] + 100 x[2t+1]
        assert_eq!(y, vec![0.5 + 10.0 + 200.0, 0.5 + 2.0 + 30.0 + 400.0, 0.5 + 4.0 + 50.0]);
    }
}

