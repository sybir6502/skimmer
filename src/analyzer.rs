//! Spectrum analysis, signal detection and per-channel decoder management.

use crate::decoder::CwDecoder;
use crate::neural;
use crate::spots::{CallTracker, Candidate, Spot};
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Target analysis bin width in Hz (also the effective CW filter bandwidth).
pub const BIN_HZ: f64 = 48.0;
/// Strongest channel level (dB above noise) fed to the neural decoder as is.
const NN_MAX_LEVEL_DB: f32 = 18.0;
const MAX_CHANNELS: usize = 250;
const DETECT_DB: f32 = 8.0;
const ACTIVATE_SCORE: f32 = 0.08;
const IDLE_SCORE: f32 = 0.02;
const IDLE_SECONDS: f32 = 30.0;
/// How long the call tracker of a quiet channel is kept for a new channel
/// on (nearly) the same frequency, and how near that must be.
const MEMORY_SECONDS: f32 = 600.0;
const MEMORY_BINS: usize = 2;
/// Default half-width (bins) of the noise-floor window: about ±2 kHz.
const NOISE_HALF_WIN: usize = 40;
/// A copy of a station's signal this much weaker, on another frequency, is
/// made by the receiver (overload), not another station with the same call.
const GHOST_DB: f32 = 10.0;
const SURE_GHOST_DB: f32 = 25.0;
/// Spots wait this long, so that the copies of one signal (which are often
/// read a moment before the strong original) can be compared with it.
const HOLD_SECONDS: f32 = 3.0;
/// A station is not spotted again on its channel for this long.
const RESPOT_SECONDS: f32 = 600.0;
/// Nearer than this a strong signal is a caller, not the original of a copy.
const COPY_HZ: f64 = 500.0;
/// How long after a spot weaker copies of it are still recognised.
const GHOST_SECONDS: f32 = 120.0;

/// A spot waiting to be compared with the other channels.
struct Held {
    frame: u64,
    bin: usize,
    /// Readings of the call on its channel.
    count: u32,
    spot: Spot,
}

#[derive(Clone, Debug)]
pub struct ChannelView {
    pub id: u64,
    pub freq_hz: f64,
    pub wpm: f32,
    pub snr_db: f32,
    pub text: String,
    /// Confidence of every byte of `text`; empty if the decoder has none.
    pub conf: Vec<f32>,
    pub call: Option<String>,
    /// Seconds since the last keyed element.
    pub quiet_s: f32,
}

struct Channel {
    id: u64,
    bin: usize,
    dec: CwDecoder,
    /// Neural decoder, running alongside `dec`; its text is shown, and its
    /// callsigns are spotted when the classic text confirms them.
    nn: Option<neural::Stream>,
    /// Callsigns from the classic decoder's text.
    calls: CallTracker,
    /// Callsigns from the neural decoder's text.
    nn_calls: CallTracker,
    /// Bayesian decoder (`--decoder bayes`); when present
    /// its text replaces the classic one.
    bayes: Option<crate::bayes::BayesDecoder>,
    /// Word in progress for `SKIMMER_CONF_LOG`: text, lowest confidence.
    log_word: (String, f32),
    idle: u64,
    /// Inputs not decoded yet (see `Analyzer::run_channels`).
    queue: Vec<Inp>,
    /// Training data from real signals (`skimmer dataset-real`).
    hv: Option<Harvest>,
}

/// One transmission of a channel, read by the Bayesian decoder: training
/// data for the neural decoder from a real recording.
pub struct Harvested {
    /// Neural input (capped as when decoding), from a little before the
    /// first element to a little after the last.
    pub features: Vec<[Complex32; 3]>,
    pub text: String,
    /// Lowest confidence of a character of `text`.
    pub min_conf: f32,
    /// Analyzer frame of the first feature.
    pub frame: u64,
    pub bin: usize,
    pub snr_db: f32,
    pub wpm: f32,
}

/// A channel cut into transmissions: runs of keying separated by
/// `HV_GAP_S` of silence (frame log-likelihood below zero).
#[derive(Default)]
struct Harvest {
    buf: std::collections::VecDeque<[Complex32; 3]>,
    in_tx: bool,
    on_run: u32,
    off_run: u32,
    text: String,
    min_conf: f32,
    start: u64,
    out: Vec<Harvested>,
}

const HV_PRE_S: f32 = 0.3;
const HV_GAP_S: f32 = 1.2;
const HV_MAX_S: f32 = 40.0;

impl Harvest {
    /// One frame: the neural input `v`, whether the key looks down, and the
    /// text the Bayesian decoder committed in it.
    fn frame(&mut self, fr: f32, frame: u64, v: [Complex32; 3], keyed: bool, text: &str, conf: &[f32], ch: (usize, f32, f32)) {
        let pre = (HV_PRE_S * fr) as usize;
        self.buf.push_back(v);
        if !self.in_tx {
            while self.buf.len() > pre {
                self.buf.pop_front();
            }
            self.on_run = if keyed { self.on_run + 1 } else { 0 };
            if self.on_run >= 3 {
                self.in_tx = true;
                self.off_run = 0;
                self.start = frame + 1 - self.buf.len() as u64;
                self.text.clear();
                self.min_conf = 1.0;
            }
            return;
        }
        self.text.push_str(text);
        for (c, &p) in text.chars().zip(conf) {
            if c != ' ' {
                self.min_conf = self.min_conf.min(p);
            }
        }
        self.off_run = if keyed { 0 } else { self.off_run + 1 };
        if self.off_run as f32 >= HV_GAP_S * fr {
            let keep = (self.buf.len() - self.off_run as usize + pre).min(self.buf.len());
            let features: Vec<_> = self.buf.drain(..).take(keep).collect();
            let text = self.text.split_whitespace().collect::<Vec<_>>().join(" ");
            if !text.is_empty() {
                self.out.push(Harvested { features, text, min_conf: self.min_conf, frame: self.start, bin: ch.0, snr_db: ch.1, wpm: ch.2 });
            }
            self.in_tx = false;
            self.on_run = 0;
        } else if self.buf.len() as f32 > HV_MAX_S * fr {
            self.buf.clear(); // too long for training: drop it
            self.in_tx = false;
            self.on_run = 0;
        }
    }
}

/// Frames of input a channel collects before it is decoded.
const BATCH: u64 = 16;

/// One frame of a channel's input.
struct Inp {
    z: Complex32,
    noise: f32,
    /// Detection score at or above `IDLE_SCORE`.
    active: bool,
    /// Neural input before the level cap.
    nn: Option<[Complex32; 3]>,
    /// For `SKIMMER_CONF_LOG`: time, frequency.
    log: Option<(f64, f64)>,
    frame: u64,
}

/// A channel's spots (bin, call, SNR, WPM) and whether it is to be dropped.
type RunOut = (Vec<(usize, Candidate, f32, f32)>, bool);

/// What every channel's decoding needs from the analyzer.
struct Ctx<'a> {
    neural: Option<&'a Arc<neural::Model>>,
    fr: f32,
    respot: u64,
    idle_frames: f32,
}

fn threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("SKIMMER_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
            .max(1)
    })
}

static BAYES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Use the Bayesian back end (`--decoder bayes`) for channels created from
/// now on.
pub fn set_bayes(on: bool) {
    BAYES.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn use_bayes() -> bool {
    BAYES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Diagnostics: SKIMMER_CONF_LOG=path writes every callsign-like word of the
/// neural decoder with the lowest confidence of its characters
/// ("unix\tkHz\tword\tconf").
fn conf_log() -> Option<&'static std::sync::Mutex<std::fs::File>> {
    static LOG: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    LOG.get_or_init(|| {
        let p = std::env::var_os("SKIMMER_CONF_LOG")?;
        std::fs::File::create(p).ok().map(std::sync::Mutex::new)
    })
    .as_ref()
}

fn log_words(log: &std::sync::Mutex<std::fs::File>, now: f64, f: f64, t: &str, conf: &[f32], cur: &mut (String, f32)) {
    use std::io::Write;
    for (ch, &p) in t.chars().zip(conf) {
        if ch != ' ' {
            if cur.0.is_empty() {
                cur.1 = p;
            }
            cur.0.push(ch);
            cur.1 = cur.1.min(p);
            continue;
        }
        let w = std::mem::take(&mut cur.0);
        for piece in crate::spots::split_glued(&w) {
            if let Some(c) = crate::spots::as_callsign(&piece) {
                let _ = writeln!(log.lock().unwrap(), "{now:.1}\t{:.2}\t{c}\t{:.3}", f / 1e3, cur.1);
            }
        }
    }
}

impl Channel {
    /// Feeds neural text. A callsign the network qualifies is spotted only
    /// if the classic decoder read exactly the same word on this channel
    /// and has not spotted it itself: on the 2026-12-19 contest recording
    /// this kept nearly all of the network's extra stations and dropped
    /// most of its misreads (spots of one decoder alone: 62% / 55% of RBN's
    /// stations, both with this check: 69%, at nearly the classic precision).
    /// Decode the queued inputs. Returns the spots and whether the channel
    /// went quiet and is to be dropped.
    fn run(&mut self, ctx: &Ctx) -> RunOut {
        let mut out = Vec::new();
        let mut retire = false;
        let queue = std::mem::take(&mut self.queue);
        for inp in &queue {
            let level = self.dec.level_db();
            if inp.active {
                self.idle = 0;
            } else {
                self.idle += 1;
            }
            retire = self.idle as f32 > ctx.idle_frames;
            self.dec.process(inp.z, inp.noise);
            let txt = self.dec.take_new();
            let mut cands = Vec::new();
            if let Some(b) = self.bayes.as_mut() {
                for s in self.dec.segs.as_mut().map(std::mem::take).unwrap_or_default() {
                    b.feed(s);
                }
                let mut keyed = false;
                for f in self.dec.frames.as_mut().map(std::mem::take).unwrap_or_default() {
                    keyed |= crate::bayes::frame_llr(f) > 0.0;
                    b.feed_frame(f);
                }
                b.tick(self.dec.space_run());
                let (t, conf) = b.take_new_conf();
                if let (Some(hv), Some(v)) = (self.hv.as_mut(), inp.nn) {
                    let a = 10f32.powf(-(level - NN_MAX_LEVEL_DB).max(0.0) / 20.0);
                    let ch = (self.bin, self.dec.snr_db(), self.dec.wpm());
                    hv.frame(ctx.fr, inp.frame, v.map(|x| x * a), keyed, &t, &conf, ch);
                }
                if !t.is_empty() {
                    self.calls.repeats = true;
                    cands = self.calls.feed_conf(&t, Some(&conf), inp.frame, ctx.respot);
                }
            } else if !txt.is_empty() {
                cands = self.calls.feed(&txt, inp.frame, ctx.respot);
                for c in &cands {
                    // The network's tracker need not spot it again.
                    self.nn_calls.mark_spotted(&c.call, inp.frame);
                }
            }
            if let (Some(m), Some(v)) = (ctx.neural, inp.nn) {
                let a = 10f32.powf(-(level - NN_MAX_LEVEL_DB).max(0.0) / 20.0);
                if let Some(st) = self.nn.as_mut() {
                    st.push(m, v.map(|x| x * a));
                    if retire {
                        st.flush(m);
                    }
                    let (t, conf) = st.take_new_conf();
                    if let (Some((now, f)), Some(log)) = (inp.log, conf_log()) {
                        log_words(log, now, f, &t, &conf, &mut self.log_word);
                    }
                    if !t.is_empty() {
                        cands.extend(self.feed_nn(&t, Some(&conf), inp.frame, ctx.respot));
                    }
                }
            }
            let (snr, wpm) = (self.dec.snr_db(), self.dec.wpm());
            for c in cands {
                if crate::spots::like_noise(snr, wpm)
                    && !self.calls.borne_out(&c.call)
                    && !self.nn_calls.borne_out(&c.call)
                {
                    // A later reading may qualify again.
                    self.calls.forget_spot(&c.call);
                    self.nn_calls.forget_spot(&c.call);
                    continue;
                }
                out.push((self.bin, c, snr, wpm));
            }
            if retire {
                break;
            }
        }
        self.queue = queue;
        self.queue.clear();
        (out, retire)
    }

    fn feed_nn(&mut self, txt: &str, conf: Option<&[f32]>, frame: u64, respot: u64) -> Vec<Candidate> {
        let mut out = Vec::new();
        for c in self.nn_calls.feed_conf(txt, conf, frame, respot) {
            // The classic reading must have the same word and must not
            // prefer a variant of it (YO4N on a channel that mostly reads
            // YO4NF).
            let alone = std::env::var_os("SKIMMER_NN_ALONE").is_some();
            let confirmed = (alone || self.dec.text.split(' ').any(|w| w == c.call)) && !self.calls.shadowed(&c.call);
            if confirmed && !self.calls.recently_spotted(&c.call, frame, respot) {
                self.calls.mark_spotted(&c.call, frame);
                out.push(c);
            } else if !confirmed {
                self.nn_calls.forget_spot(&c.call);
            }
        }
        out
    }
}

/// Raw per-frame values of three neighbouring bins, for training data.
pub struct Tap {
    pub bin: usize,
    /// Bins `bin-1, bin, bin+1`, phase-compensated and divided by the noise
    /// amplitude of `bin`.
    pub frames: Vec<[Complex32; 3]>,
    /// Input sample index at the centre of each frame.
    pub centers: Vec<u64>,
}

pub struct Analyzer {
    pub fs: f64,
    pub center_hz: f64,
    n: usize,
    hop: usize,
    window: Vec<f32>,
    norm: f32,
    fft: Arc<dyn Fft<f32>>,
    inbuf: Vec<Complex32>,
    buf: Vec<Complex32>,
    scratch: Vec<Complex32>,
    lo: usize,
    pub nb: usize,
    pdb: Vec<f32>,
    avg: Vec<f32>,
    avg_db: Vec<f32>,
    noise_lin: Vec<f32>,
    noise_db: Vec<f32>,
    score: Vec<f32>,
    channels: Vec<Channel>,
    next_id: u64,
    pub frame: u64,
    pub fr: f32,
    wf_acc: Vec<f32>,
    wf_count: usize,
    pub wf_every: usize,
    /// Waterfall columns produced since last drain (values 0..255, index 0 = lowest freq).
    pub wf_out: Vec<Vec<u8>>,
    /// Spots produced since last drain.
    pub spots_out: Vec<Spot>,
    sel: Vec<f32>,
    /// Noise correlation between frames d apart (same bin).
    rho: Vec<f32>,
    noise_half_win: usize,
    pub tap: Option<Tap>,
    /// Cut every channel into transmissions read by the Bayesian decoder
    /// (`harvested`), for `skimmer dataset-real`.
    pub harvest: bool,
    pub harvested: Vec<Harvested>,
    /// Keep the views of removed channels in `retired` (for evaluation).
    pub keep_retired: bool,
    pub retired: Vec<ChannelView>,
    /// Call trackers of channels that went quiet: (bin, frame, calls,
    /// nn_calls). A station that calls CQ and then listens longer than
    /// IDLE_SECONDS (common on VHF) gets its channel back with what was read
    /// before, so the readings of several calls add up.
    memory: Vec<(usize, u64, CallTracker, CallTracker)>,
    held: Vec<Held>,
    /// Spots passed on lately: (frame, bin, call, SNR).
    released: Vec<(u64, usize, String, f32)>,
    consumed: u64,
    neural: Option<Arc<neural::Model>>,
    /// Unix time of the first sample (recordings): spot times then follow
    /// the position in the input instead of the wall clock.
    pub start_unix: Option<f64>,
}

/// FFT length for bins of about `BIN_HZ`: a power of two where one fits
/// (48, 96, 192 kHz...), otherwise a multiple of 64. At 64 kHz a power of
/// two would give 62.5 Hz bins and 500 frames/s, a third off what the neural
/// decoder was trained on.
fn fft_size(fs: f64) -> usize {
    let n = fs / BIN_HZ;
    let p = n.log2().round().exp2();
    if (p / n - 1.0).abs() < 0.1 { p as usize } else { ((n / 64.0).round() as usize).max(1) * 64 }
}

impl Analyzer {
    pub fn new(fs: f64, center_hz: f64) -> Self {
        let n = fft_size(fs);
        let hop = n / 8;
        let window: Vec<f32> = (0..n)
            .map(|i| {
                let x = std::f32::consts::PI * 2.0 * i as f32 / n as f32;
                0.5 - 0.5 * x.cos()
            })
            .collect();
        let wsum: f32 = window.iter().sum();
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(n);
        let scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        let usable = (0.84 * n as f64 / 2.0) as usize; // bins each side of centre
        let lo = n / 2 - usable;
        let nb = 2 * usable + 1;
        let fr = (fs / hop as f64) as f32;
        let w2: f32 = window.iter().map(|w| w * w).sum();
        let rho = (0..=64)
            .map(|d| {
                let sh = d * hop;
                if sh >= n {
                    0.0
                } else {
                    (0..n - sh).map(|i| window[i] * window[i + sh]).sum::<f32>() / w2
                }
            })
            .collect();
        Self {
            fs,
            center_hz,
            n,
            hop,
            window,
            norm: 1.0 / (wsum * wsum),
            fft,
            inbuf: Vec::with_capacity(n * 4),
            buf: vec![Complex32::new(0.0, 0.0); n],
            scratch,
            lo,
            nb,
            pdb: vec![-200.0; nb],
            avg: vec![0.0; nb],
            avg_db: vec![-200.0; nb],
            noise_lin: vec![1e-20; nb],
            noise_db: vec![-200.0; nb],
            score: vec![0.0; nb],
            channels: Vec::new(),
            next_id: 1,
            frame: 0,
            fr,
            wf_acc: vec![-100.0; nb],
            wf_count: 0,
            wf_every: (fr / 40.0).round().max(1.0) as usize,
            wf_out: Vec::new(),
            spots_out: Vec::new(),
            sel: Vec::new(),
            rho,
            noise_half_win: NOISE_HALF_WIN,
            tap: None,
            harvest: false,
            harvested: Vec::new(),
            keep_retired: false,
            retired: Vec::new(),
            memory: Vec::new(),
            held: Vec::new(),
            released: Vec::new(),
            consumed: 0,
            start_unix: None,
            neural: None,
        }
    }

    /// Decode text with a neural network instead of the classic decoder.
    pub fn set_neural(&mut self, m: Arc<neural::Model>) {
        self.neural = Some(m);
    }

    /// Bins `b-1, b, b+1` divided by the noise amplitude of `b` (the neural
    /// decoder's input, also written by `skimmer dataset`).
    fn nn_input(&self, b: usize) -> [Complex32; 3] {
        // No cap. (`nn_input_capped(b, f32::INFINITY)` would scale by
        // 10^(-inf) = 0: every frame zero, as the neural decoder and
        // `skimmer dataset` got for a while.)
        let a = 1.0 / self.noise_lin[b].sqrt();
        [self.bin_value(b - 1) * a, self.bin_value(b) * a, self.bin_value(b + 1) * a]
    }

    /// Narrow the noise-floor window, for inputs whose noise is not flat
    /// (transceiver audio follows the receiver's filter shape).
    pub fn set_noise_half_win(&mut self, bins: usize) {
        self.noise_half_win = bins.max(3);
    }

    /// Complex output of bin `i`, phase-compensated so that a tone at the bin
    /// centre keeps a constant phase from frame to frame.
    fn bin_value(&self, i: usize) -> Complex32 {
        let n = self.n as i64;
        let k = (self.lo + i) as i64 - n / 2;
        let idx = (self.lo + i + self.n / 2) % self.n;
        let ph = (k * self.hop as i64 * self.frame as i64).rem_euclid(n);
        let rot = Complex32::from_polar(1.0, -2.0 * std::f32::consts::PI * ph as f32 / n as f32);
        self.buf[idx] * self.norm.sqrt() * rot
    }

    pub fn bin_freq(&self, i: f64) -> f64 {
        self.center_hz + (self.lo as f64 + i - (self.n / 2) as f64) * self.fs / self.n as f64
    }

    pub fn freq_range(&self) -> (f64, f64) {
        (self.bin_freq(0.0), self.bin_freq((self.nb - 1) as f64))
    }

    pub fn process(&mut self, samples: &[Complex32]) {
        self.inbuf.extend_from_slice(samples);
        let mut start = 0;
        while self.inbuf.len() - start >= self.n {
            self.frame_at(start);
            start += self.hop;
        }
        self.inbuf.drain(..start);
        self.consumed += start as u64;
    }

    fn frame_at(&mut self, start: usize) {
        let n = self.n;
        for i in 0..n {
            self.buf[i] = self.inbuf[start + i] * self.window[i];
        }
        self.fft.process_with_scratch(&mut self.buf, &mut self.scratch);
        self.frame += 1;
        if let Some(b) = self.tap.as_ref().map(|t| t.bin) {
            let v = self.nn_input(b);
            let c = self.consumed + start as u64 + n as u64 / 2;
            let tap = self.tap.as_mut().unwrap();
            tap.frames.push(v);
            tap.centers.push(c);
        }

        let a_avg = (1.0 / (self.fr * 1.0)).max(1.0 / self.frame as f32);
        let a_sc = 1.0 / (self.fr * 2.0);
        let det = 10f32.powf(DETECT_DB / 10.0);
        for i in 0..self.nb {
            let k = (self.lo + i + n / 2) % n;
            let p = self.buf[k].norm_sqr() * self.norm;
            self.pdb[i] = 10.0 * (p + 1e-30).log10();
            self.avg[i] += a_avg * (p - self.avg[i]);
            let ind = if p > self.noise_lin[i] * det { 1.0 } else { 0.0 };
            self.score[i] += a_sc * (ind - self.score[i]);
            let v = self.pdb[i] - self.noise_db[i];
            if v > self.wf_acc[i] {
                self.wf_acc[i] = v;
            }
        }

        if self.frame % 16 == 1 {
            self.update_noise();
            self.detect();
        }

        // Waterfall
        self.wf_count += 1;
        if self.wf_count >= self.wf_every {
            self.wf_count = 0;
            let col: Vec<u8> = self
                .wf_acc
                .iter()
                .map(|&v| ((v + 1.0) / 30.0 * 255.0).clamp(0.0, 255.0) as u8)
                .collect();
            self.wf_out.push(col);
            self.wf_acc.iter_mut().for_each(|v| *v = -100.0);
        }

        // Decoders. Each channel's inputs are queued and the channels are
        // decoded in parallel every `BATCH` frames (before `detect`).
        let nn_on = self.neural.is_some() || self.harvest;
        let log_on = conf_log().is_some();
        let now = if log_on { self.time_now() } else { 0.0 };
        for i in 0..self.channels.len() {
            let bin = self.channels[i].bin;
            let inp = Inp {
                z: self.bin_value(bin),
                noise: self.noise_lin[bin],
                active: self.score[bin] >= IDLE_SCORE,
                nn: nn_on.then(|| self.nn_input(bin)),
                log: log_on.then(|| (now, self.refined_freq(bin))),
                frame: self.frame,
            };
            self.channels[i].queue.push(inp);
        }
        if self.frame.is_multiple_of(BATCH) {
            self.run_channels();
        }
    }

    /// Decode the queued inputs of every channel, in parallel; spot what
    /// they found and drop the channels that went quiet.
    fn run_channels(&mut self) {
        let ctx = Ctx {
            neural: self.neural.as_ref(),
            fr: self.fr,
            respot: (RESPOT_SECONDS * self.fr) as u64,
            idle_frames: IDLE_SECONDS * self.fr,
        };
        let n = self.channels.len();
        let threads = threads().min(n.div_ceil(4)).max(1);
        let mut res: Vec<RunOut> = Vec::with_capacity(n);
        if threads <= 1 {
            res.extend(self.channels.iter_mut().map(|ch| ch.run(&ctx)));
        } else {
            // Channels differ a lot in cost: threads take them one by one.
            let work = std::sync::Mutex::new(self.channels.iter_mut().enumerate());
            let (ctx, work) = (&ctx, &work);
            let mut got: Vec<(usize, RunOut)> = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..threads)
                    .map(|_| {
                        sc.spawn(move || {
                            let mut v = Vec::new();
                            loop {
                                let next = work.lock().unwrap().next();
                                let Some((i, ch)) = next else { break };
                                v.push((i, ch.run(ctx)));
                            }
                            v
                        })
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().expect("channel decoder panicked")).collect()
            });
            got.sort_unstable_by_key(|g| g.0);
            res.extend(got.into_iter().map(|g| g.1));
        }
        let mut new_spots = Vec::new();
        let mut keep = Vec::with_capacity(n);
        for (mut c, (spots, retire)) in std::mem::take(&mut self.channels).into_iter().zip(res) {
            new_spots.extend(spots);
            if let Some(hv) = c.hv.as_mut() {
                self.harvested.append(&mut hv.out);
            }
            if retire {
                if self.keep_retired {
                    let v = self.view(&c);
                    self.retired.push(v);
                }
                self.memory.push((c.bin, self.frame, c.calls, c.nn_calls));
            } else {
                keep.push(c);
            }
        }
        self.channels = keep;
        // A neighbouring channel (the same signal split in two, or
        // the station's own frequency next to a caller) that read a better
        // variant of the call cancels the spot: HA1DA next to HA1DAE.
        let near_hz = 200.0;
        new_spots.retain(|(bin, c, _, _)| {
            let f = self.bin_freq(*bin as f64);
            let Some(me) = self.channels.iter().find(|ch| ch.bin == *bin) else { return true };
            let n = me.calls.count(&c.call).max(1);
            !self.channels.iter().any(|ch| {
                ch.bin != *bin && (self.bin_freq(ch.bin as f64) - f).abs() <= near_hz && ch.calls.better_variant_of(&c.call, n)
            })
        });
        self.push_spots(new_spots);
        self.release_spots(false);
    }

    /// Pass on the spots that have waited long enough (or all of them),
    /// without the copies of a much stronger signal: a receiver overloaded by
    /// a nearby station shows it on dozens of other frequencies.
    fn release_spots(&mut self, all: bool) {
        let hold = (HOLD_SECONDS * self.fr) as u64;
        let (frame, remember) = (self.frame, (GHOST_SECONDS * self.fr) as u64);
        let respot = (RESPOT_SECONDS * self.fr) as u64;
        self.released.retain(|r| frame.saturating_sub(r.0) < remember);
        let mut i = 0;
        while i < self.held.len() {
            let h = &self.held[i];
            if !all && self.frame.saturating_sub(h.frame) < hold {
                i += 1;
                continue;
            }
            let (call, snr) = (&h.spot.call, h.spot.snr_db);
            // Read on a copy only: the spot belongs to the strong original.
            let original = self
                .channels
                .iter()
                .filter(|ch| (self.bin_freq(ch.bin as f64) - h.spot.freq_hz).abs() > COPY_HZ)
                .filter(|ch| ch.dec.snr_db() >= snr + SURE_GHOST_DB && ch.calls.heard(call))
                .max_by(|a, b| a.dec.snr_db().total_cmp(&b.dec.snr_db()))
                .map(|ch| (ch.bin, ch.dec.snr_db(), ch.dec.wpm(), ch.calls.recently_spotted(call, frame, respot)));
            if let Some((bin, snr_db, wpm, false)) = original {
                let freq_hz = self.refined_freq(bin);
                let call = call.clone();
                let copy = self.held[i].bin;
                let cq = self.held.iter().any(|o| o.spot.call == call && o.spot.cq);
                for ch in self.channels.iter_mut() {
                    if ch.bin == bin {
                        ch.calls.mark_spotted(&call, frame);
                    } else if ch.bin == copy {
                        ch.calls.forget_spot(&call);
                    }
                }
                let h = &mut self.held[i];
                h.bin = bin;
                h.spot = Spot { freq_hz, snr_db, wpm, cq, ..h.spot.clone() };
                continue;
            }
            // Nobody calls CQ on two frequencies at once.
            let twin = self.held.iter().any(|o| {
                o.bin != h.bin && o.spot.call == *call && o.spot.cq && h.spot.cq && (o.spot.snr_db, h.bin) > (snr, o.bin)
            });
            let ghost = twin
                || self.released.iter().any(|r| r.1 != h.bin && r.2 == *call && r.3 >= snr + GHOST_DB)
                || self.channels.iter().any(|ch| {
                    // A signal this much stronger needs to have read the
                    // call only once: its copies may be read more often.
                    let sure = ch.dec.snr_db() >= snr + SURE_GHOST_DB && ch.calls.heard(call);
                    ch.bin != h.bin
                        && ch.dec.snr_db() >= snr + GHOST_DB
                        && (sure || ch.calls.count(call) >= h.count || ch.calls.better_variant_of(call, h.count))
                });
            if ghost {
                // Not spotted here: a later reading may qualify again. The
                // twin stays in the list until its own turn.
                let h = self.held.remove(i);
                if let Some(ch) = self.channels.iter_mut().find(|ch| ch.bin == h.bin) {
                    ch.calls.forget_spot(&h.spot.call);
                }
            } else {
                // Its copies must still find it: they are dropped with it.
                let h = self.held.remove(i);
                self.held.retain(|o| {
                    !(o.spot.call == h.spot.call && o.spot.cq && h.spot.cq && o.bin != h.bin && o.spot.snr_db <= h.spot.snr_db)
                });
                self.released.push((self.frame, h.bin, h.spot.call.clone(), h.spot.snr_db));
                self.spots_out.push(h.spot);
                i = 0;
            }
        }
    }

    fn now_unix(&self) -> u64 {
        match self.start_unix {
            Some(t0) => (t0 + self.consumed as f64 / self.fs) as u64,
            None => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        }
    }

    fn push_spots(&mut self, new_spots: Vec<(usize, Candidate, f32, f32)>) {
        let now = self.now_unix();
        for (bin, c, snr, wpm) in new_spots {
            let freq_hz = self.refined_freq(bin);
            let count = self.channels.iter().find(|ch| ch.bin == bin).map_or(1, |ch| ch.calls.count(&c.call).max(1));
            let spot = Spot { freq_hz, call: c.call, snr_db: snr, wpm, cq: c.cq, unix_time: now };
            self.held.push(Held { frame: self.frame, bin, count, spot });
        }
    }

    fn update_noise(&mut self) {
        for i in 0..self.nb {
            self.avg_db[i] = 10.0 * (self.avg[i] + 1e-30).log10();
        }
        let nb = self.nb;
        for i in 0..nb {
            let a = i.saturating_sub(self.noise_half_win);
            let b = (i + self.noise_half_win + 1).min(nb);
            self.sel.clear();
            self.sel.extend_from_slice(&self.avg[a..b]);
            let k = self.sel.len() * 3 / 10;
            let (_, v, _) = self
                .sel
                .select_nth_unstable_by(k, |x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            self.noise_lin[i] = (*v).max(1e-30);
            self.noise_db[i] = 10.0 * self.noise_lin[i].log10();
        }
    }

    /// True if bin `i` looks like a sidelobe/leakage of a much stronger nearby signal.
    fn dominated(&self, i: usize) -> bool {
        for d in 2..=10usize {
            let lim = self.avg_db[i] + 30.0 + 5.0 * (d as f32 - 2.0);
            if i >= d && self.avg_db[i - d] > lim {
                return true;
            }
            if i + d < self.nb && self.avg_db[i + d] > lim {
                return true;
            }
        }
        false
    }

    fn detect(&mut self) {
        // Drop channels that turned out to be leakage of a stronger neighbour.
        let chans = std::mem::take(&mut self.channels);
        let (keep, mut gone): (Vec<_>, Vec<_>) = chans.into_iter().partition(|c| !self.dominated(c.bin));
        // Text the network has not delivered yet still counts.
        let mut new_spots = Vec::new();
        for c in gone.iter_mut() {
            if let (Some(st), Some(m)) = (c.nn.as_mut(), self.neural.as_ref()) {
                st.flush(m);
                let (t, conf) = st.take_new_conf();
                for call in c.feed_nn(&t, Some(&conf), self.frame, (RESPOT_SECONDS * self.fr) as u64) {
                    new_spots.push((c.bin, call, c.dec.snr_db(), c.dec.wpm()));
                }
            }
        }
        self.push_spots(new_spots);
        if self.keep_retired {
            for c in &gone {
                let v = self.view(c);
                self.retired.push(v);
            }
        }
        self.channels = keep;
        let (frame, keep_for) = (self.frame, (MEMORY_SECONDS * self.fr) as u64);
        self.memory.retain(|m| frame.saturating_sub(m.1) < keep_for);

        for i in 3..self.nb - 3 {
            if self.channels.len() >= MAX_CHANNELS {
                break;
            }
            if self.score[i] < ACTIVATE_SCORE {
                continue;
            }
            let v = self.avg_db[i];
            if v < self.avg_db[i - 1]
                || v <= self.avg_db[i + 1]
                || v < self.avg_db[i - 2]
                || v < self.avg_db[i + 2]
            {
                continue;
            }
            if self.dominated(i) {
                continue;
            }
            if self.channels.iter().any(|c| c.bin.abs_diff(i) <= 2) {
                continue;
            }
            // The nearest remembered channel within MEMORY_BINS (the
            // station may have drifted a little).
            let mem = self
                .memory
                .iter()
                .enumerate()
                .filter(|(_, m)| m.0.abs_diff(i) <= MEMORY_BINS)
                .min_by_key(|(_, m)| m.0.abs_diff(i))
                .map(|(k, _)| k);
            let (calls, nn_calls) = match mem {
                Some(k) => {
                    let m = self.memory.swap_remove(k);
                    (m.2, m.3)
                }
                None => (CallTracker::default(), CallTracker::default()),
            };
            self.channels.push(Channel {
                id: self.next_id,
                bin: i,
                dec: {
                    let off = (self.refined_freq(i) - self.bin_freq(i as f64)) as f32;
                    let mut d = CwDecoder::new(self.fr, &self.rho, off);
                    if let Ok(t) = std::env::var("SKIMMER_TRACE")
                        && let Ok(f) = t.parse::<f64>() {
                            d.trace = (self.bin_freq(i as f64) - f * 1e3).abs() < 60.0;
                        }
                    if use_bayes() && crate::bayes::frame_mode() {
                        d.frames = Some(Vec::new());
                    } else if use_bayes() {
                        d.segs = Some(Vec::new());
                    }
                    d
                },
                nn: self.neural.as_ref().map(|_| neural::Stream::new()),
                bayes: use_bayes().then(|| crate::bayes::BayesDecoder::new(self.fr)),
                calls,
                nn_calls,
                log_word: (String::new(), 1.0),
                idle: 0,
                queue: Vec::with_capacity(BATCH as usize),
                hv: self.harvest.then(Harvest::default),
            });
            self.next_id += 1;
        }
    }

    fn refined_freq(&self, bin: usize) -> f64 {
        let mut d = 0.0;
        if bin > 0 && bin + 1 < self.nb {
            let (a, b, c) = (self.avg_db[bin - 1], self.avg_db[bin], self.avg_db[bin + 1]);
            let den = a - 2.0 * b + c;
            if den.abs() > 1e-6 {
                d = (0.5 * (a - c) / den).clamp(-0.5, 0.5) as f64;
            }
        }
        self.bin_freq(bin as f64 + d)
    }

    fn view(&self, c: &Channel) -> ChannelView {
        ChannelView {
            id: c.id,
            freq_hz: self.refined_freq(c.bin),
            wpm: c.dec.wpm(),
            snr_db: c.dec.snr_db(),
            text: match (&c.nn, &c.bayes) {
                (Some(s), _) => s.text.clone(),
                (None, Some(b)) => b.text.clone(),
                _ => c.dec.text.clone(),
            },
            conf: match (&c.nn, &c.bayes) {
                (None, Some(b)) => b.conf.clone(),
                _ => Vec::new(),
            },
            call: c.calls.best_call().map(|s| s.to_string()),
            quiet_s: (self.frame.saturating_sub(c.dec.last_mark_frame)) as f32 / self.fr,
        }
    }

    /// Bin nearest to frequency `hz`.
    pub fn bin_of(&self, hz: f64) -> usize {
        let i = (hz - self.center_hz) * self.n as f64 / self.fs + (self.n / 2) as f64 - self.lo as f64;
        (i.round().max(0.0) as usize).min(self.nb - 1)
    }

    /// Unix time of the newest processed sample (recording time when
    /// `start_unix` is set, the wall clock otherwise).
    pub fn time_now(&self) -> f64 {
        match self.start_unix {
            Some(t0) => t0 + self.consumed as f64 / self.fs,
            None => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0),
        }
    }

    pub fn views(&self) -> Vec<ChannelView> {
        let mut v: Vec<ChannelView> = self.channels.iter().map(|c| self.view(c)).collect();
        v.sort_by(|a, b| a.freq_hz.partial_cmp(&b.freq_hz).unwrap());
        v
    }

    /// Flush pending characters at end of input (e.g. file decoding).
    pub fn finish(&mut self) {
        self.run_channels();
        self.release_spots(true);
        for _ in 0..(self.fr as usize * 2) {
            for ch in self.channels.iter_mut() {
                ch.dec.process(Complex32::new(0.0, 0.0), self.noise_lin[ch.bin]);
            }
        }
        for ch in self.channels.iter_mut() {
            let t = ch.dec.take_new();
            let _ = ch.calls.feed(&t, self.frame, u64::MAX);
            if let (Some(st), Some(m)) = (ch.nn.as_mut(), self.neural.as_ref()) {
                st.finish(m);
                let (t, conf) = st.take_new_conf();
                let _ = ch.feed_nn(&t, Some(&conf), self.frame, u64::MAX);
            }
        }
        if self.neural.is_some() && std::env::var_os("SKIMMER_NN_STATS").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!(
                "nn steps: run {} ({} elsewhere), skipped {}, left out {}",
                neural::STEPS_RUN.load(Relaxed),
                neural::STEPS_REMOTE.load(Relaxed),
                neural::STEPS_SKIPPED.load(Relaxed),
                neural::STEPS_SHED.load(Relaxed)
            );
        }
    }
}

#[cfg(test)]
mod nn_input_tests {
    use super::*;

    #[test]
    fn bins_near_48_hz_at_any_rate() {
        for fs in [6000.0, 6250.0, 48e3, 96e3, 192e3] {
            assert!(fft_size(fs).is_power_of_two(), "{fs}");
        }
        for fs in [6000.0, 6250.0, 48e3, 64e3, 96e3, 192e3, 250e3, 384e3, 2e6, 2.4e6] {
            let bin = fs / fft_size(fs) as f64;
            assert!((bin - BIN_HZ).abs() < 5.0, "{fs}: {bin} Hz");
        }
        assert_eq!(fft_size(64e3), 1344);
    }

    /// The neural input of a carrier is not zero.
    #[test]
    fn nn_input_is_not_zero() {
        let fs = 6000.0;
        let mut an = Analyzer::new(fs, 0.0);
        let f = an.bin_freq(100.0);
        let x: Vec<Complex32> = (0..fs as usize)
            .map(|i| Complex32::from_polar(1.0, 2.0 * std::f32::consts::PI * (f * i as f64 / fs) as f32))
            .collect();
        an.process(&x);
        let v = an.nn_input(100);
        assert!(v[1].norm() > 1.0, "{v:?}");
    }
}
