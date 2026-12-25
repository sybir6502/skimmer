//! Bayesian back end for the CW decoder: instead of deciding each mark and
//! space on its own, it keeps a beam of hypotheses about the whole sequence
//! and lets the most probable one win.
//!
//! Input: the raw marks and spaces of the classic decoder's slicer (lengths
//! corrected for the slicing bias, and how far the envelope was from the
//! threshold). Each hypothesis has its own dot length (speed), the Morse
//! elements of the character in progress and the text not yet committed.
//!
//! A mark can be a dot, a dash or noise; the space before it an element gap,
//! a character gap, a word gap or a fade inside one element. Every reading is
//! scored by
//! * the length: log-normal around 1, 3 or 7 dot lengths;
//! * how real the segment looks: a short blip barely above the threshold is
//!   likely noise, a gap barely below it likely a fade;
//! * how common the character is.
//!
//! Interpretation of a mark is delayed until the next space is understood
//! (a fade joins marks, a noise blip joins spaces). Text is committed when
//! nearly all of the probability agrees on it; the share that agrees is the
//! character's confidence.

use crate::morse;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;

/// One analysis frame for the frame-level (threshold-free) mode: envelope,
/// noise and signal level (dB) and the length of the averaging window.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub x: f32,
    pub n: f32,
    pub s: f32,
    pub len: f32,
}

/// One raw mark (`on`) or space from the slicer.
#[derive(Clone, Copy, Debug)]
pub struct Seg {
    pub on: bool,
    /// Length in frames, corrected for the slicing bias.
    pub len: f32,
    /// Mean distance of the envelope from the threshold (dB): positive for
    /// marks, negative for spaces; near zero means doubtful.
    pub margin: f32,
}

/// A short ASCII string kept inline, so hypotheses copy without allocating.
#[derive(Clone, Copy)]
struct Small<const N: usize> {
    len: u8,
    buf: [u8; N],
}

impl<const N: usize> Default for Small<N> {
    fn default() -> Self {
        Small { len: 0, buf: [0; N] }
    }
}

impl<const N: usize> Small<N> {
    /// Appends an ASCII character; a full buffer drops it.
    fn push(&mut self, c: char) {
        if (self.len as usize) < N && c.is_ascii() {
            self.buf[self.len as usize] = c as u8;
            self.len += 1;
        }
    }
    fn clear(&mut self) {
        self.len = 0;
    }
    fn drain_front(&mut self, n: usize) {
        let n = n.min(self.len as usize);
        self.buf.copy_within(n..self.len as usize, 0);
        self.len -= n as u8;
    }
}

impl<const N: usize> std::ops::Deref for Small<N> {
    type Target = str;
    fn deref(&self) -> &str {
        // only ASCII is ever stored
        std::str::from_utf8(&self.buf[..self.len as usize]).unwrap_or("")
    }
}

impl<const N: usize> Hash for Small<N> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.buf[..self.len as usize].hash(state);
    }
}

#[derive(Clone, Copy)]
struct Hyp {
    /// Log probability, relative to the best hypothesis.
    score: f32,
    /// Dot length (frames).
    dot: f32,
    /// Elements of the character in progress.
    code: Small<8>,
    /// Mark not yet classified (waits for the following space).
    mark: Option<f32>,
    /// Space accumulated since that mark (noise blips included).
    space: f32,
    /// Text not yet committed.
    pending: Small<32>,
    /// This sender's character gap in dots (3 by the book; some stretch it).
    cgap: f32,
    /// The word in progress (committed or not).
    word: Small<16>,
    /// Frame mode: key state and frames spent in it.
    on: bool,
    run: f32,
}

impl Hyp {
    /// Hypotheses with equal keys only differ slightly in speed or timing;
    /// the less likely one is dropped.
    fn key(&self) -> u64 {
        let run = if self.on || self.run < 8.0 * self.dot { (self.run / self.dot * 4.0) as i64 } else { -1 };
        let mark = self.mark.map_or(-1, |m| (m / self.dot * 4.0) as i64);
        // FNV-1a over the code and the pending text (SipHash is slower).
        let mut v: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in self.code.as_bytes().iter().chain([&b'|']).chain(self.pending.as_bytes()) {
            v = (v ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        for x in [mark, (self.dot.ln() * 25.0) as i64, self.on as i64, run] {
            v = (v.rotate_left(5) ^ x as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
        v
    }

    fn push_char(&mut self, c: char) {
        self.pending.push(c);
        self.word.push(c);
    }

    /// Ends the word: a callsign in the call database is likelier than
    /// one that only looks like a callsign (YO4NF against YO4N).
    fn end_word(&mut self) {
        let w = std::mem::take(&mut self.word);
        if crate::spots::as_callsign(&w).is_some() {
            self.score += match crate::spots::scp_known(&w) {
                Some(true) => par().scp_bonus,
                Some(false) => -par().scp_pen,
                None => 0.0,
            };
        }
        self.pending.push(' ');
    }
}

const BEAM: usize = 48;
/// Frame mode: only hypotheses within this of the best may change state.
const SPAWN_SPAN: f32 = 12.0;
/// Hypotheses this much less likely than the best are dropped.
const SCORE_SPAN: f32 = 30.0;
/// Tunable parameters (SKIMMER_BAYES="sig_mark,sig_gap,margin0,margin_k,
/// word_pen,fade_pen,scp_bonus,scp_pen,llr_w,llr_clip,toggle_pen,squelch").
struct Par {
    sig_mark: f32,
    sig_gap: f32,
    margin0: f32,
    margin_k: f32,
    word_pen: f32,
    fade_pen: f32,
    scp_bonus: f32,
    scp_pen: f32,
    llr_w: f32,
    llr_clip: f32,
    toggle_pen: f32,
    squelch: f32,
}

fn par() -> &'static Par {
    static P: OnceLock<Par> = OnceLock::new();
    P.get_or_init(|| {
        let v: Vec<f32> = std::env::var("SKIMMER_BAYES")
            .ok()
            .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_default();
        let g = |i: usize, d: f32| v.get(i).copied().unwrap_or(d);
        Par { sig_mark: g(0, 0.38), sig_gap: g(1, 0.32), margin0: g(2, 0.5), margin_k: g(3, 1.5), word_pen: g(4, 0.5), fade_pen: g(5, 3.0), scp_bonus: g(6, 0.0), scp_pen: g(7, 0.0), llr_w: g(8, 3.0), llr_clip: g(9, 8.0), toggle_pen: g(10, 1.0), squelch: g(11, 4.0) }
    })
}
/// Share of probability that must agree before text is committed.
const COMMIT: f32 = 0.98;
/// Pending text longer than this is committed from the best hypothesis.
const MAX_PENDING: usize = 8;
/// Starting speeds (WPM).
const START_WPM: [f32; 9] = [8.0, 11.0, 14.0, 18.0, 22.0, 27.0, 32.0, 38.0, 45.0];

/// A mark this long is a carrier (a beacon's key-down, tuning), not a dash:
/// it is dropped and ends the word instead of being scored and teaching the
/// hypothesis a speed several times too slow.
fn is_carrier(m: f32, dot: f32, fr: f32) -> bool {
    m > 8.0 * dot && m > fr
}

impl Hyp {
    /// Drops a carrier: the character in progress is lost, the word ends.
    fn carrier(&mut self) {
        self.mark = None;
        self.code.clear();
        if !self.word.is_empty() {
            self.end_word();
        }
    }
}

fn lognorm(x: f32, mean: f32, sigma: f32) -> f32 {
    let d = (x.max(0.1) / mean).ln() / sigma;
    -0.5 * d * d
}

/// log(1 / (1 + e^-x)), stable.
fn log_sigmoid(x: f32) -> f32 {
    if x > 0.0 { -(-x).exp().ln_1p() } else { x - x.exp().ln_1p() }
}

/// Log prior of each character (rough frequencies in amateur CW traffic:
/// English letters, many digits from calls, reports and serial numbers).
fn char_prior(c: char) -> f32 {
    static P: OnceLock<HashMap<char, f32>> = OnceLock::new();
    let p = P.get_or_init(|| {
        let w: &[(char, f32)] = &[
            ('E', 11.0), ('T', 9.0), ('A', 7.5), ('O', 6.5), ('I', 6.0), ('N', 6.5), ('S', 6.0),
            ('R', 6.0), ('H', 4.0), ('D', 4.0), ('L', 3.5), ('C', 3.5), ('U', 3.0), ('M', 2.5),
            ('W', 2.5), ('F', 2.0), ('G', 2.0), ('Y', 2.0), ('P', 2.0), ('B', 1.8), ('V', 1.2),
            ('K', 3.0), ('J', 0.6), ('X', 0.7), ('Q', 1.0), ('Z', 0.6), ('0', 1.5), ('1', 2.0),
            ('2', 2.0), ('3', 1.8), ('4', 1.5), ('5', 3.0), ('6', 1.3), ('7', 1.3), ('8', 1.2),
            ('9', 1.5), ('/', 0.4), ('?', 0.3), ('=', 0.1), ('.', 0.05), (',', 0.05),
        ];
        let sum: f32 = w.iter().map(|x| x.1).sum();
        w.iter().map(|&(c, v)| (c, (v / sum).ln())).collect()
    });
    p.get(&c).copied().unwrap_or(-9.0)
}

/// Codes that are a proper prefix of some character's code.
fn is_prefix(code: &str) -> bool {
    static P: OnceLock<HashSet<String>> = OnceLock::new();
    let set = P.get_or_init(|| {
        let mut s = HashSet::new();
        for c in (b'A'..=b'Z').chain(b'0'..=b'9').chain(*b"/?=.,") {
            if let Some(code) = morse::encode(c as char) {
                for k in 0..code.len() {
                    s.insert(code[..k].to_string());
                }
            }
        }
        s
    });
    set.contains(code)
}

/// The character for `code` and its log prior; unknown codes are possible
/// (a missed element) but unlikely.
fn char_of(code: &str) -> (char, f32) {
    match morse::decode(code).and_then(|s| s.chars().next()) {
        Some(c) => (c, char_prior(c)),
        None => ('*', -12.0),
    }
}

pub struct BayesDecoder {
    fr: f32,
    hyps: Vec<Hyp>,
    /// A long silence was already treated as the end of a word; the space
    /// still running is not counted again.
    flushed: bool,
    /// Committed text (bounded) and what was added since `take_new`.
    pub text: String,
    /// Confidence of every character of `text` (ASCII only: one per byte).
    pub conf: Vec<f32>,
    new_text: String,
    new_conf: Vec<f32>,
    /// Frame mode: log-likelihood ratios (key down : key up) of the frames
    /// not yet processed (look-ahead).
    look: std::collections::VecDeque<f32>,
}

/// Frames of look-ahead before a key change is considered.
const LOOK: usize = 3;

/// Frame mode: decode the envelope frame by frame rather than the slicer's
/// marks and spaces (SKIMMER_BAYES_FRAMES=0 returns to the latter).
pub fn frame_mode() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("SKIMMER_BAYES_FRAMES").map_or(true, |v| v != "0"))
}

/// ln I0(z), the modified Bessel function.
fn ln_i0(z: f32) -> f32 {
    if z < 3.0 {
        let q = z * z / 4.0;
        (1.0 + q + q * q / 4.0 + q * q * q / 36.0 + q * q * q * q / 576.0).ln()
    } else {
        z - 0.5 * (2.0 * std::f32::consts::PI * z).ln() + 1.0 / (8.0 * z)
    }
}

/// Carrier power relative to the measured signal level.
const QSB_LEVELS: [f32; 3] = [1.0, 0.5, 0.25];
const QSB_PRIOR: [f32; 3] = [0.85, 0.12, 0.03];

/// Log-likelihood ratio of key down against key up for one frame: a carrier
/// of the measured level in Gaussian noise (Rician envelope) against noise
/// alone, divided by the number of correlated frames in the average.
pub fn frame_llr(f: Frame) -> f32 {
    let p = par();
    if f.s - f.n < p.squelch {
        return -p.llr_clip / f.len.max(1.0) * p.llr_w;
    }
    let pw = 10f32.powf((f.x - f.n) / 10.0);
    let snr = (10f32.powf((f.s - f.n) / 10.0) - 1.0).max(0.1);
    // The carrier's level is not known exactly (QSB): average over a few.
    let ls = QSB_LEVELS.map(|k| -k * snr + ln_i0(2.0 * (k * snr * pw).sqrt()));
    let mx = ls.iter().copied().fold(f32::MIN, f32::max);
    let l = mx + ls.iter().zip(QSB_PRIOR).map(|(v, w)| w * (v - mx).exp()).sum::<f32>().ln();
    l.clamp(-p.llr_clip, p.llr_clip) / f.len.max(1.0) * p.llr_w
}

const MAX_TEXT: usize = 4000;

impl BayesDecoder {
    pub fn new(frame_rate: f32) -> Self {
        let mut d = BayesDecoder {
            fr: frame_rate,
            hyps: Vec::new(),
            flushed: true,
            text: String::new(),
            conf: Vec::new(),
            new_text: String::new(),
            new_conf: Vec::new(),
            look: std::collections::VecDeque::new(),
        };
        d.reset();
        d
    }

    fn reset(&mut self) {
        let keep: Vec<f32> = self.hyps.iter().take(3).map(|h| h.dot).collect();
        self.hyps = START_WPM
            .iter()
            .map(|w| 1.2 * self.fr / w)
            .chain(keep)
            .map(|dot| Hyp { score: 0.0, dot, code: Small::default(), mark: None, space: 0.0, pending: Small::default(), cgap: 3.0, word: Small::default(), on: false, run: 1e4 })
            .collect();
    }

    pub fn take_new_conf(&mut self) -> (String, Vec<f32>) {
        (std::mem::take(&mut self.new_text), std::mem::take(&mut self.new_conf))
    }

    pub fn feed(&mut self, s: Seg) {
        if !s.on {
            if self.flushed {
                return; // already ended as a word gap
            }
            for h in &mut self.hyps {
                h.space += s.len;
            }
            return;
        }
        self.flushed = false;
        let mut next = Vec::with_capacity(self.hyps.len() * 8);
        for h in &self.hyps {
            if h.mark.is_some_and(|m| is_carrier(m, h.dot, self.fr)) {
                let mut h = *h;
                h.carrier();
                expand_mark(&h, s, &mut next);
            } else {
                expand_mark(h, s, &mut next);
            }
        }
        self.prune(next);
        self.commit(false);
    }

    /// Called every frame with the length of the space in progress: a long
    /// silence ends the word without waiting for the next mark.
    pub fn tick(&mut self, space_run: Option<f32>) {
        let Some(run) = space_run else { return };
        if !self.look.is_empty() {
            return; // frame mode ends words itself
        }
        if self.flushed || run < 7.0 * self.hyps[0].dot.max(0.02 * self.fr) {
            return;
        }
        let mut next = Vec::with_capacity(self.hyps.len());
        for h in &self.hyps {
            let mut h = *h;
            h.space += run;
            if h.mark.is_some_and(|m| is_carrier(m, h.dot, self.fr)) {
                h.carrier();
            }
            if let Some(m) = h.mark.take() {
                let Some(score) = classify_mark(&mut h, m) else { continue };
                h.score += score;
            }
            if !h.code.is_empty() {
                let (c, p) = char_of(&h.code);
                h.score += p;
                h.push_char(c);
                h.code.clear();
            }
            if !h.word.is_empty() {
                h.end_word();
            }
            h.space = 0.0;
            next.push(h);
        }
        if next.is_empty() {
            self.reset();
        } else {
            self.prune(next);
            self.commit(true);
        }
        self.flushed = true;
    }

    /// Frame mode: one frame of the envelope.
    pub fn feed_frame(&mut self, f: Frame) {
        self.look.push_back(frame_llr(f));
        if self.look.len() <= LOOK {
            return;
        }
        let ahead: f32 = self.look.iter().skip(1).sum();
        let l = self.look.pop_front().unwrap_or(0.0);
        let tp = par().toggle_pen;
        let mut next = Vec::new();
        for h in &self.hyps {
            if h.run < (0.2 * h.dot).max(2.0) || h.score < -SPAWN_SPAN {
                continue;
            }
            if h.on && l + ahead < 0.0 {
                let mut n = *h;
                n.on = false;
                if is_carrier(n.run, n.dot, self.fr) {
                    n.carrier();
                } else {
                    n.mark = Some(n.run);
                }
                n.run = 0.0;
                n.score -= tp;
                next.push(n);
            } else if !h.on && l + ahead > 0.0 {
                expand_on(h, &mut next);
            }
        }
        let changed = !next.is_empty();
        let mut hyps = std::mem::take(&mut self.hyps);
        hyps.extend(next);
        // All in the same state: the frame changes no score relative to another.
        let uniform = !changed && hyps.iter().all(|h| h.on == hyps[0].on);
        let mut finished = false;
        for h in &mut hyps {
            if !uniform {
                h.score += if h.on { 0.5 * l } else { -0.5 * l };
            }
            h.run += 1.0;
            if !h.on && h.run >= 7.0 * h.dot && (h.mark.is_some() || !h.code.is_empty() || !h.word.is_empty()) {
                // long silence: the word is over
                if let Some(m) = h.mark.take() {
                    match classify_mark(h, m) {
                        Some(sc) => h.score += sc,
                        None => h.score = f32::NEG_INFINITY,
                    }
                }
                if !h.code.is_empty() {
                    let (c, p) = char_of(&h.code);
                    h.score += p;
                    h.push_char(c);
                    h.code.clear();
                }
                if !h.word.is_empty() {
                    h.end_word();
                }
                finished = true;
            }
        }
        if uniform && !finished {
            self.hyps = hyps;
            return;
        }
        hyps.retain(|h| h.score.is_finite());
        if hyps.is_empty() {
            self.reset();
            return;
        }
        if changed {
            self.prune(hyps);
        } else {
            hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
            let best = hyps[0].score;
            for h in &mut hyps {
                h.score -= best;
            }
            self.hyps = hyps;
        }
        let b = &self.hyps[0];
        let idle = !b.on && b.run >= 7.0 * b.dot && b.mark.is_none() && b.code.is_empty() && b.word.is_empty();
        if idle && !b.pending.is_empty() {
            self.commit(true);
        } else if changed {
            self.commit(false);
        }
    }

    fn prune(&mut self, mut next: Vec<Hyp>) {
        next.sort_by(|a, b| b.score.total_cmp(&a.score));
        // Merge hypotheses that only differ slightly in speed.
        let mut seen: Vec<u64> = Vec::with_capacity(BEAM);
        let floor = next[0].score - SCORE_SPAN;
        next.retain(|h| {
            if h.score < floor || seen.len() >= BEAM {
                return false;
            }
            let k = h.key();
            if seen.contains(&k) {
                return false;
            }
            seen.push(k);
            true
        });
        let best = next[0].score;
        for h in &mut next {
            h.score -= best;
        }
        self.hyps = next;
    }

    /// Commit text the beam agrees on; with `all`, everything of the best
    /// hypothesis.
    fn commit(&mut self, all: bool) {
        if self.hyps[0].pending.is_empty() {
            return;
        }
        let w: Vec<f32> = self.hyps.iter().map(|h| h.score.exp()).collect();
        let total: f32 = w.iter().sum();
        let best = self.hyps[0].pending;
        let mut n = 0;
        let mut conf = Vec::new();
        for (i, _) in best.char_indices() {
            let pre = &best[..=i];
            let agree: f32 = self.hyps.iter().zip(&w).filter(|(h, _)| h.pending.starts_with(pre)).map(|(_, w)| w).sum::<f32>() / total;
            if agree < COMMIT && !all && best.len() - i <= MAX_PENDING {
                break;
            }
            conf.push(agree);
            n = i + 1;
        }
        if n == 0 {
            return;
        }
        let out = best[..n].to_string();
        for h in &mut self.hyps {
            if h.pending.starts_with(&out) {
                h.pending.drain_front(n);
            } else {
                h.score = f32::NEG_INFINITY; // disagrees with what was committed
            }
        }
        self.hyps.retain(|h| h.score.is_finite());
        for (c, p) in out.chars().zip(conf) {
            if c == ' ' && (self.text.is_empty() || self.text.ends_with(' ')) {
                continue;
            }
            self.text.push(c);
            self.conf.push(p);
            self.new_text.push(c);
            self.new_conf.push(p);
        }
        if self.text.len() > MAX_TEXT {
            let cut = self.text.len() - MAX_TEXT / 2;
            self.text.drain(..cut);
            self.conf.drain(..cut);
        }
    }
}

/// Score `m` as a dot or a dash of `h` (the better of the two) and append
/// it to `h.code`; None if the code cannot continue.
fn classify_mark(h: &mut Hyp, m: f32) -> Option<f32> {
    if h.code.len() >= 7 || !is_prefix(&h.code) {
        return None;
    }
    let sd = lognorm(m, h.dot, par().sig_mark);
    let sa = lognorm(m, 3.0 * h.dot, par().sig_mark);
    let (e, s, est) = if sd >= sa { ('.', sd, m) } else { ('-', sa, m / 3.0) };
    h.code.push(e);
    h.dot += 0.15 * (est - h.dot);
    Some(s)
}

/// All readings of hypothesis `h` followed by mark `s`.
fn expand_mark(h: &Hyp, s: Seg, out: &mut Vec<Hyp>) {
    // Prior that the mark is real, from how clearly it rose above the
    // threshold (a blip of 1 dB is often noise, 6 dB rarely).
    let p = par();
    let real = log_sigmoid((s.margin - p.margin0) * p.margin_k);
    let fake = log_sigmoid(-(s.margin - p.margin0) * p.margin_k) - 1.0;

    // Noise: the space simply continues.
    if h.mark.is_some() {
        let mut n = *h;
        n.space += s.len;
        n.score += fake;
        out.push(n);
    }

    let Some(prev) = h.mark else {
        // A blip in the silence between transmissions.
        let mut n = *h;
        n.score += fake;
        out.push(n);
        // Start of a word: nothing before this mark to classify.
        let mut n = *h;
        n.mark = Some(s.len);
        n.space = 0.0;
        n.score += real;
        out.push(n);
        return;
    };
    let gap = h.space;

    // Fade inside one element: the marks join.
    if gap < 0.6 * h.dot {
        let mut n = *h;
        n.mark = Some(prev + gap + s.len);
        n.space = 0.0;
        n.score += real - p.fade_pen + lognorm(gap, 0.15 * h.dot, 0.8);
        out.push(n);
    }

    // A real gap after a real element: classify the previous mark first.
    let mut base = *h;
    let Some(ms) = classify_mark(&mut base, prev) else { return };
    base.score += ms + real;
    base.mark = Some(s.len);
    base.space = 0.0;
    gap_branches(base, gap, out);
}

/// Frame mode: hypothesis `h` (key up) goes down.
fn expand_on(h: &Hyp, out: &mut Vec<Hyp>) {
    let gap = h.run;
    let mut base = *h;
    base.on = true;
    base.run = 0.0;
    base.score -= par().toggle_pen;
    let Some(prev) = base.mark.take() else {
        out.push(base); // start of a word
        return;
    };
    let Some(ms) = classify_mark(&mut base, prev) else { return };
    base.score += ms;
    gap_branches(base, gap, out);
}

/// The readings of a real gap of `gap` frames after the element just
/// classified into `base.code`.
fn gap_branches(base: Hyp, gap: f32, out: &mut Vec<Hyp>) {
    let p = par();
    let dot = base.dot;

    // Element gap: the character continues.
    if base.code.len() < 7 && is_prefix(&base.code) {
        let mut n = base;
        n.score += lognorm(gap, dot, par().sig_gap);
        n.dot += 0.05 * (gap - n.dot);
        out.push(n);
    }
    // Character gap and word gap: the character ends.
    let (c, cp) = char_of(&base.code);
    let mut n = base;
    n.code.clear();
    n.push_char(c);
    n.score += cp;
    let mut w = n;
    n.score += lognorm(gap, n.cgap * dot, par().sig_gap);
    n.cgap = (n.cgap + 0.15 * (gap / dot - n.cgap)).clamp(2.5, 5.0);
    out.push(n);
    w.end_word();
    let wgap = (7.0f32).max(1.8 * w.cgap) * dot;
    w.score += if gap >= wgap { 0.0 } else { lognorm(gap, wgap, par().sig_gap) } - p.word_pen;
    out.push(w);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed perfect keying of `text` at `dot` frames per dot.
    fn key(d: &mut BayesDecoder, text: &str, dot: f32) {
        for word in text.split(' ') {
            for (ci, ch) in word.chars().enumerate() {
                if ci > 0 {
                    d.feed(Seg { on: false, len: 3.0 * dot, margin: -8.0 });
                }
                for (ei, e) in morse::encode(ch).unwrap().chars().enumerate() {
                    if ei > 0 {
                        d.feed(Seg { on: false, len: dot, margin: -8.0 });
                    }
                    d.feed(Seg { on: true, len: if e == '-' { 3.0 * dot } else { dot }, margin: 8.0 });
                }
            }
            d.feed(Seg { on: false, len: 7.0 * dot, margin: -8.0 });
        }
        d.tick(Some(20.0 * dot));
    }

    #[test]
    fn carrier_does_not_slow_the_speed() {
        // A beacon (frame mode): its call, a long key-down, the call again.
        // The carrier must not be taken for a dash that teaches a speed
        // fifty times too slow.
        let dot = 15usize;
        let mut keys = vec![false; 40];
        let send = |keys: &mut Vec<bool>, text: &str| {
            for word in text.split(' ') {
                for ch in word.chars() {
                    for e in morse::encode(ch).unwrap().chars() {
                        keys.extend(std::iter::repeat_n(true, if e == '-' { 3 * dot } else { dot }));
                        keys.extend(std::iter::repeat_n(false, dot));
                    }
                    keys.extend(std::iter::repeat_n(false, 2 * dot));
                }
                keys.extend(std::iter::repeat_n(false, 4 * dot));
            }
        };
        send(&mut keys, "SR5TDM KO01KX");
        keys.extend(std::iter::repeat_n(true, 4000)); // 10 s carrier
        keys.extend(std::iter::repeat_n(false, 400));
        send(&mut keys, "SR5TDM SR5TDM");
        keys.extend(std::iter::repeat_n(false, 200));
        let mut d = BayesDecoder::new(400.0);
        for k in keys {
            let x = if k { 20.0 } else { 0.0 };
            d.feed_frame(Frame { x, n: 0.0, s: 20.0, len: 1.0 });
        }
        assert_eq!(d.text.split_whitespace().collect::<Vec<_>>(), ["SR5TDM", "KO01KX", "SR5TDM", "SR5TDM"]);
    }

    #[test]
    fn decodes_clean_keying() {
        for dot in [8.0, 15.0, 40.0] {
            let mut d = BayesDecoder::new(400.0);
            key(&mut d, "CQ TEST SP5ABC SP5ABC TEST", dot);
            assert_eq!(d.text.trim(), "CQ TEST SP5ABC SP5ABC TEST", "dot {dot}");
        }
    }

    #[test]
    fn frame_mode_decodes_noisy_keying() {
        // deterministic pseudo-noise
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let dot = 15usize;
        let mut keys = vec![false; 40];
        for word in "CQ TEST SP5ABC".split(' ') {
            for ch in word.chars() {
                for e in morse::encode(ch).unwrap().chars() {
                    keys.extend(std::iter::repeat_n(true, if e == '-' { 3 * dot } else { dot }));
                    keys.extend(std::iter::repeat_n(false, dot));
                }
                keys.extend(std::iter::repeat_n(false, 2 * dot));
            }
            keys.extend(std::iter::repeat_n(false, 4 * dot));
        }
        keys.extend(std::iter::repeat_n(false, 200));
        let mut d = BayesDecoder::new(400.0);
        for k in keys {
            // power: noise exponential (mean 1), carrier 8 dB above
            let noise = -(rnd().max(1e-6)).ln() * 0.3;
            let p = if k { 6.3 + noise } else { noise };
            let x = 10.0 * p.log10();
            d.feed_frame(Frame { x, n: 10.0 * 0.3f32.log10(), s: 8.0, len: 1.0 });
        }
        assert_eq!(d.text.trim(), "CQ TEST SP5ABC");
    }

    #[test]
    fn ignores_noise_blip_and_fade() {
        let mut d = BayesDecoder::new(400.0);
        let dot = 15.0;
        key(&mut d, "TEST", dot);
        // "K" (-.-) with a noise blip in the first gap and a fade in the last dash
        let segs = [
            (true, 45.0, 8.0),
            (false, 6.0, -8.0),
            (true, 2.0, 0.5),
            (false, 7.0, -8.0),
            (true, 15.0, 8.0),
            (false, 15.0, -8.0),
            (true, 20.0, 8.0),
            (false, 3.0, -0.5),
            (true, 22.0, 8.0),
            (false, 120.0, -8.0),
        ];
        for (on, len, margin) in segs {
            d.feed(Seg { on, len, margin });
        }
        d.tick(Some(200.0));
        assert_eq!(d.text.trim(), "TEST K");
    }
}
