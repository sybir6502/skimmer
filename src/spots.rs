//! Callsign extraction from decoded text and spot generation.

use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// Known callsigns (Super Check Partial, MASTER.SCP). When loaded, a call
/// that is not in it needs more readings before it is spotted.
static SCP: OnceLock<HashSet<String>> = OnceLock::new();

/// Load a MASTER.SCP file (one call per line; `#` and `!` lines skipped).
/// Returns the number of calls. Only the first call in a process takes effect.
pub fn load_scp(path: &std::path::Path) -> std::io::Result<usize> {
    let text = std::fs::read_to_string(path)?;
    let set: HashSet<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .map(|l| l.to_ascii_uppercase())
        .collect();
    let n = set.len();
    let _ = SCP.set(set);
    Ok(n)
}

/// Some(true/false) if a call database is loaded, None otherwise.
pub fn scp_known(call: &str) -> Option<bool> {
    let scp = SCP.get()?;
    let base = call.split('/').max_by_key(|p| p.len()).unwrap_or(call);
    Some(scp.contains(base))
}

fn call_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^([A-Z]{1,2}|[0-9][A-Z]{1,2}|[A-Z][0-9])[0-9]{1,2}[A-Z]{1,4}$").unwrap()
    })
}

/// Returns the normalized callsign if `tok` looks like an amateur callsign
/// (optionally with /P, /M, /QRP, /digit or a prefix like SP/).
pub fn as_callsign(tok: &str) -> Option<String> {
    let tok = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '/');
    if tok.len() < 3 || tok.len() > 12 {
        return None;
    }
    let parts: Vec<&str> = tok.split('/').collect();
    if parts.len() > 3 || parts.iter().any(|p| p.is_empty()) {
        return None;
    }
    let base = parts.iter().max_by_key(|p| p.len())?;
    if !call_re().is_match(base) {
        return None;
    }
    // A contest report run into a callsign ("5NN3T") is not a callsign.
    if base.starts_with("5NN") {
        return None;
    }
    // A Maidenhead locator (beacons and VHF exchanges send them: KO01KX)
    // looks like a callsign; only one in the call database is taken as such.
    if parts.len() == 1 && is_locator(tok) && scp_known(tok) != Some(true) {
        return None;
    }
    Some(tok.to_string())
}

/// Six-character Maidenhead locator: field AA-RR, square 00-99, subsquare AA-XX.
fn is_locator(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 6
        && b[..2].iter().all(|c| (b'A'..=b'R').contains(c))
        && b[2..4].iter().all(u8::is_ascii_digit)
        && b[4..].iter().all(|c| (b'A'..=b'X').contains(c))
}

#[derive(Clone, Debug)]
pub struct Spot {
    pub freq_hz: f64,
    pub call: String,
    pub snr_db: f32,
    pub wpm: f32,
    pub cq: bool,
    pub unix_time: u64,
}

impl Spot {
    pub fn utc_hhmm(&self) -> String {
        let s = self.unix_time;
        format!("{:02}{:02}", (s / 3600) % 24, (s / 60) % 60)
    }

    /// DX-cluster style line.
    pub fn cluster_line(&self, spotter: &str) -> String {
        let comment = format!(
            "{:>2} dB  {:>2} WPM  {}",
            self.snr_db.round() as i32,
            self.wpm.round() as i32,
            if self.cq { "CQ" } else { "DE" }
        );
        format!(
            "DX de {:<10}{:>8.1}  {:<13}{:<31}{}Z",
            format!("{spotter}:"),
            self.freq_hz / 1000.0,
            self.call,
            comment,
            self.utc_hhmm()
        )
    }
}

/// Per-channel callsign tracker.
#[derive(Default)]
pub struct CallTracker {
    words: Vec<String>,
    partial: String,
    /// Confidence of each character of `partial`.
    partial_conf: Vec<f32>,
    seen: HashMap<String, (u32, bool)>, // count, seen in CQ/DE/TEST context
    /// Readings below `min_conf()`: count, seen in context.
    unsure: HashMap<String, (u32, bool)>,
    /// An uncertain reading that repeats an earlier one counts (set for the
    /// Bayesian decoder, whose doubt is often only about the last letter).
    pub repeats: bool,
    /// Per call: readings as a calling station ("CQ TEST <CALL>",
    /// "<CALL> TEST") and as a station being answered ("<CALL> 5NN 28").
    role: HashMap<String, (u32, u32)>,
    /// Call read last: its spot waits for the next word, which tells
    /// whether it is calling CQ or being answered.
    pending: Option<String>,
    spotted: HashMap<String, u64>,      // call -> last spot frame
    /// Calls whose last spot was DE (not yet corrected to CQ).
    spotted_de: std::collections::HashSet<String>,
}

pub struct Candidate {
    pub call: String,
    pub cq: bool,
}

const CONTEXT_BEFORE: &[&str] = &["CQ", "DE", "TEST", "QRZ", "QRZ?"];
/// DE with an element lost or added; taken as DE right after CQ only.
const GARBLED_DE: &[&str] = &["D", "DI", "TE", "NE"];
const CONTEXT_AFTER: &[&str] = &["TEST", "CQ", "K", "UP"];
/// Short words that follow a callsign in normal CW traffic and must not be
/// glued onto it ("SP5A K" is not SP5AK).
const NOT_SUFFIX: &[&str] = &[
    "K", "KN", "SK", "AR", "BK", "R", "RR", "TU", "UR", "ES", "DE", "CQ", "UP", "QRZ", "QRL",
    "QSL", "QRS", "QRQ", "PSE", "AGN", "TNX", "TKS", "GL", "GM", "GA", "GE", "GN", "FB", "OM",
    "HW", "HR", "OP", "NAME", "QTH", "RST", "WX", "TEST", "NR", "EE", "E", "T", "I", "IS",
    "SRI", "CFM", "ALL", "VY", "DR", "BT", "HI",
];

impl CallTracker {
    /// Feed newly decoded text; returns callsigns that qualify for a spot.
    pub fn feed(&mut self, text: &str, frame: u64, respot_frames: u64) -> Vec<Candidate> {
        self.feed_conf(text, None, frame, respot_frames)
    }

    /// As `feed`, with the decoder's confidence of each character. A word
    /// whose least certain character is below `min_conf()` still gives
    /// context to its neighbours but does not count as a reading.
    pub fn feed_conf(&mut self, text: &str, conf: Option<&[f32]>, frame: u64, respot_frames: u64) -> Vec<Candidate> {
        let mut out = Vec::new();
        for (i, ch) in text.chars().enumerate() {
            if ch == ' ' {
                if !self.partial.is_empty() {
                    let w = std::mem::take(&mut self.partial);
                    let conf = std::mem::take(&mut self.partial_conf);
                    let mut at = 0;
                    for piece in split_glued(&w) {
                        // The pieces follow each other in the word.
                        let end = at + piece.len();
                        let sure = conf[at..end].iter().all(|&p| p >= min_conf());
                        at = end;
                        self.word(piece, sure, frame, respot_frames, &mut out);
                    }
                }
            } else {
                let p = conf.and_then(|c| c.get(i)).copied().unwrap_or(1.0);
                if !ch.is_ascii() {
                    continue;
                }
                self.partial.push(ch);
                self.partial_conf.push(p);
                if self.partial.len() > MAX_WORD {
                    self.partial.clear();
                    self.partial_conf.clear();
                }
            }
        }
        out
    }

    fn word(&mut self, w: String, sure: bool, frame: u64, respot: u64, out: &mut Vec<Candidate>) {
        // A long gap between characters can split a callsign in two
        // ("IZ2F ME"); glue a short letter group back onto the callsign before
        // it if the result is a callsign, and take back the count of the part.
        let mut w = w;
        if (1..=3).contains(&w.len())
            && w.bytes().all(|c| c.is_ascii_uppercase())
            && !NOT_SUFFIX.contains(&w.as_str())
            && let Some(prev) = self.words.last().and_then(|p| as_callsign(p))
            && !prev.contains('/')
            && let Some(merged) = as_callsign(&format!("{prev}{w}"))
            // A call in the call database stays whole when the glued
            // result is not in it ("SP5DNA X": X is a misread K).
            && !(scp_known(&prev) == Some(true) && scp_known(&merged) == Some(false))
        {
            if let Some(e) = self.seen.get_mut(&prev) {
                e.0 = e.0.saturating_sub(1);
                if e.0 == 0 {
                    self.seen.remove(&prev);
                }
            }
            self.words.pop();
            if self.pending.as_deref() == Some(prev.as_str()) {
                self.pending = None;
            }
            w = merged;
        }
        // A report right after a call: the station is being answered
        // ("RV6HV 5NN 28"), a caller rather than the one calling CQ.
        if is_report(&w)
            && let Some(prev) = self.words.last().and_then(|p| as_callsign(p))
        {
            self.role.entry(prev).or_default().1 += 1;
        }
        // Context for the previous word: "<CALL> TEST", "<CALL> K"
        if CONTEXT_AFTER.contains(&w.as_str())
            && let Some(prev) = self.words.last().and_then(|p| as_callsign(p))
                && let Some(e) = self.seen.get_mut(&prev) {
                    e.1 = true;
                    if w == "TEST" || w == "CQ" {
                        self.role.entry(prev.clone()).or_default().0 += 1;
                    }
                    if self.pending.as_deref() != Some(prev.as_str()) {
                        let cq = self.calls_cq(&prev);
                        self.check(prev.clone(), cq, frame, respot, out);
                    }
                }
        // The call read last is decided now, unless it is repeated.
        if let Some(p) = self.pending.take() {
            if as_callsign(&w).as_deref() == Some(p.as_str()) {
                self.pending = Some(p);
            } else {
                let cq = self.calls_cq(&p);
                self.check(p, cq, frame, respot, out);
            }
        }
        if let Some(call) = as_callsign(&w) {
            let prev = |n: usize| self.words.iter().rev().nth(n).map(String::as_str);
            let ctx = prev(0).is_some_and(|p| {
                CONTEXT_BEFORE.contains(&p) || (GARBLED_DE.contains(&p) && prev(1) == Some("CQ"))
            });
            // Two uncertain readings that agree are as good as a certain one,
            // next to CQ or DE: clicks read as dots repeat too (5H5H).
            let mut ctx = ctx;
            let sure = sure || {
                let h = self.unsure.entry(call.clone()).or_insert((0, false));
                h.0 += 1;
                h.1 |= ctx;
                ctx = h.1;
                self.repeats && h.0 >= 2 && h.1
            };
            if sure {
                // Calling CQ: the call follows CQ/TEST/QRZ, or DE after CQ
                // ("CQ CQ DE SP5A"); a repeated call counts as its first.
                let before = self.words.iter().rev().find(|p| **p != call).map(String::as_str);
                // "YP5A TEST DL5NO": TEST ended YP5A's call, DL5NO answers.
                let after_call = || {
                    self.words.iter().rev().skip_while(|p| **p == call).nth(1).is_some_and(|p| as_callsign(p).is_some())
                };
                let cq_here = match before {
                    Some("CQ" | "QRZ" | "QRZ?") => true,
                    Some("TEST") => !after_call(),
                    Some("DE") => self.words.iter().rev().take(4).any(|p| p == "CQ" || p == "TEST"),
                    Some(d) if GARBLED_DE.contains(&d) => {
                        self.words.iter().rev().skip_while(|p| **p == call).nth(1).is_some_and(|p| p == "CQ")
                    }
                    _ => false,
                };
                if cq_here {
                    self.role.entry(call.clone()).or_default().0 += 1;
                }
                let e = self.seen.entry(call.clone()).or_insert((0, false));
                e.0 += 1;
                e.1 |= ctx;
                if let Some(p) = self.pending.replace(call.clone())
                    && p != call
                {
                    let cq = self.calls_cq(&p);
                    self.check(p, cq, frame, respot, out);
                }
            }
        }
        self.words.push(w);
        if self.words.len() > 16 {
            self.words.remove(0);
        }
    }

    /// The call is spotted as CQ when it was read calling (CQ, TEST) clearly
    /// more often than being answered with a report.
    fn calls_cq(&self, call: &str) -> bool {
        let (cq, answered) = self.role.get(call).copied().unwrap_or_default();
        cq > 2 * answered
    }

    fn check(&mut self, call: String, cq: bool, frame: u64, respot: u64, out: &mut Vec<Candidate>) {
        let (count, ctx) = self.seen[&call];
        let ok = match scp_known(&call) {
            // Unknown to the call database: most such reads are misreads.
            // Three characters (E9A, T7X): usually a longer call cut short.
            Some(false) if call.len() <= 3 => count >= 6,
            Some(false) => (count >= 3 && ctx) || count >= 5,
            _ => (count >= 2 && ctx) || count >= 3,
        };
        if !ok {
            return;
        }
        // A recent spot is not repeated, except once to correct DE to CQ
        // when the station turns out to be calling CQ.
        if let Some(&last) = self.spotted.get(&call)
            && frame.saturating_sub(last) < respot
            && !(cq && self.spotted_de.remove(&call))
        {
            return;
        }
        if self.has_better_variant(&call, count) {
            return;
        }
        self.spotted.insert(call.clone(), frame);
        if !cq {
            self.spotted_de.insert(call.clone());
        }
        out.push(Candidate { call, cq });
    }

    /// True if another call on this channel makes `call` (read `count`
    /// times) look like a misread of it:
    /// * a one-character variant read at least as often (W1AV vs W1AW), a
    ///   call with a fragment of the next word glued on (RC9ATEI next to
    ///   RC9A) or missing its first or last characters (IK1P next to IK1PMR);
    /// * for a call unknown to the call database, also a call read at least
    ///   twice as often that starts or ends the same way (BG0T next to
    ///   BG0DLA, T4LM next to RU4LM, Z3U next to Z32TO): a running station's
    ///   call, cut short or misread in one place.
    fn has_better_variant(&self, call: &str, count: u32) -> bool {
        let unknown = scp_known(call) == Some(false);
        self.seen.iter().any(|(c, (n, _))| {
            c != call
                && ((*n >= count && (near(c, call) || overlaps(c, call)))
                    || (unknown && *n >= 2 * count.max(1) && same_ends(c, call)))
        })
    }

    /// How many times `call` was read on this channel.
    pub fn count(&self, call: &str) -> u32 {
        self.seen.get(call).map_or(0, |e| e.0)
    }

    /// True if `call` was read on this channel, however uncertainly.
    pub fn heard(&self, call: &str) -> bool {
        self.seen.contains_key(call) || self.unsure.contains_key(call)
    }

    /// True if a call read on this channel makes `call`, read `count`
    /// times on a neighbouring channel, look like a misread of it.
    pub fn better_variant_of(&self, call: &str, count: u32) -> bool {
        self.has_better_variant(call, count)
    }

    /// True if this channel's reading of `call` would not be spotted
    /// because a better variant of it was read here.
    pub fn shadowed(&self, call: &str) -> bool {
        let count = self.seen.get(call).map_or(1, |e| e.0.max(1));
        self.has_better_variant(call, count)
    }

    /// True if `call` was spotted less than `respot` frames ago.
    pub fn recently_spotted(&self, call: &str, frame: u64, respot: u64) -> bool {
        self.spotted.get(call).is_some_and(|&last| frame.saturating_sub(last) < respot)
    }

    /// Record a spot of `call` made elsewhere (by the other decoder).
    pub fn mark_spotted(&mut self, call: &str, frame: u64) {
        self.spotted.insert(call.to_string(), frame);
    }

    /// True if the words read last bear `call` out: it follows CQ, DE, TEST
    /// or QRZ, precedes TEST or CQ, or was read twice among them. A channel
    /// that reads noise for hours collects enough readings of a chance call
    /// (EI9E, E5E) for a spot, but they are far apart.
    pub fn borne_out(&self, call: &str) -> bool {
        let w = &self.words;
        let is = |i: usize| as_callsign(&w[i]).as_deref() == Some(call);
        let at: Vec<usize> = (0..w.len()).filter(|&i| is(i)).collect();
        at.len() >= 2
            || at.iter().any(|&i| {
                let before = i.checked_sub(1).map(|j| w[j].as_str());
                before.is_some_and(|p| {
                    CONTEXT_BEFORE.contains(&p) || (GARBLED_DE.contains(&p) && i >= 2 && w[i - 2] == "CQ")
                }) || w.get(i + 1).is_some_and(|n| n == "TEST" || n == "CQ")
            })
    }

    /// Undo a candidate that was not spotted after all, so that a later
    /// reading can qualify again.
    pub fn forget_spot(&mut self, call: &str) {
        self.spotted.remove(call);
        self.spotted_de.remove(call);
    }

    /// Most recently confirmed callsign on this channel.
    pub fn best_call(&self) -> Option<&str> {
        self.spotted
            .iter()
            .max_by_key(|(_, f)| **f)
            .map(|(c, _)| c.as_str())
    }
}

/// Noise is read as short clicks: a weak signal at close to the highest speed
/// the decoder knows. A spot there needs `CallTracker::borne_out`.
pub fn like_noise(snr_db: f32, wpm: f32) -> bool {
    snr_db < 12.0 && wpm >= 45.0
}

/// A signal report as sent in contests (5NN, 599, misread ENN or 5NT, or
/// glued to the serial number: 5NN28).
fn is_report(w: &str) -> bool {
    ["5NN", "ENN", "5NT", "TNN", "55N", "599", "5N9"].iter().any(|r| w.starts_with(r)) || w == "5N"
}

/// Readings less certain than this do not count (neural decoder only).
fn min_conf() -> f32 {
    static V: OnceLock<f32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("SKIMMER_CONF_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5))
}

/// Longest run of characters without a space that is kept as a word. Many
/// operators (and memory keyers) send a whole call without word spaces:
/// "CQCQCQDESQ5TKSQ5TKSQ5TKPSEK".
const MAX_WORD: usize = 80;
/// Words longer than this are split only when all of it makes sense
/// (`split_run`): in a long run of noise a callsign turns up by chance.
const MAX_LOOSE: usize = 20;

/// Words that a fast sender often runs into the callsign next to them.
const GLUE_WORDS: &[&str] = &["TEST", "QRZ", "5NN", "CQ", "DE", "TU", "PSE"];

/// Words a run without spaces is made of, besides callsigns.
const RUN_WORDS: &[&str] = &["TEST", "QRZ", "PSE", "CQ", "DE", "DX", "TU", "UP", "KN", "AR", "SK", "K"];

/// `s` split into `RUN_WORDS` from the start; `None` if anything is left over.
fn run_words(s: &str) -> Option<Vec<String>> {
    if s.is_empty() {
        return Some(Vec::new());
    }
    RUN_WORDS.iter().find_map(|w| {
        let mut rest = run_words(s.strip_prefix(w)?)?;
        rest.insert(0, w.to_string());
        Some(rest)
    })
}

/// The text between callsigns in a run: known words, or known words at the
/// ends with misread characters left between them.
fn run_gap(s: &str) -> Vec<String> {
    if let Some(v) = run_words(s) {
        return v;
    }
    if as_callsign(s).is_some() {
        return vec![s.to_string()];
    }
    // The longest known tail ("..DE" before a call; a lone K is more likely
    // the end of a misread call), then the longest head.
    let tail = (1..s.len()).find(|&i| &s[i..] != "K" && run_words(&s[i..]).is_some()).unwrap_or(s.len());
    let head = (1..tail).rev().find(|&i| run_words(&s[..i]).is_some()).unwrap_or(0);
    let mut v = run_words(&s[..head]).unwrap_or_default();
    v.push(s[head..tail].to_string());
    v.extend(run_words(&s[tail..]).unwrap_or_default());
    v
}

/// Clicks are read as runs of dots, which repeat like a call ("5H5H5H5H").
/// Real calls of dots alone exist (S55HI): they count in the call database
/// or in a run with CQ or DE.
fn only_dots(call: &str) -> bool {
    call.bytes().all(|c| b"EISH5".contains(&c)) && scp_known(call) != Some(true)
}

/// Split a run without word spaces: a callsign sent at least twice in it
/// ("DESQ5TKSQ5TKPSEK"), or once with nothing but known words around it.
/// `None` if there is no such callsign and the run is not all known words.
fn split_run(w: &str) -> Option<Vec<String>> {
    if !w.is_ascii() {
        return None;
    }
    if let Some(v) = run_words(w) {
        return (v.len() > 1).then_some(v);
    }
    // "CQCQCQD", "CTCCQCQD": the DE before a call, cut short, after at least
    // two CQ and perhaps a misread start.
    if let Some((cqs, d)) = GARBLED_DE.iter().find_map(|d| Some((w.strip_suffix(d)?, d))) {
        let head = cqs.trim_end_matches("CQ");
        let n = (cqs.len() - head.len()) / 2;
        if n >= 2 && head.len() <= 6 {
            let head = (!head.is_empty()).then(|| head.to_string());
            return Some(head.into_iter().chain(vec!["CQ".to_string(); n]).chain([d.to_string()]).collect());
        }
    }
    // The repeated callsign that covers most of the run: SQ5TK rather than
    // its part Q5TK or the shifted Q5TKS.
    let known = |s: &str| s.is_empty() || run_words(s).is_some();
    let clicks = !["CQ", "DE", "TEST", "QRZ"].iter().any(|k| w.contains(k));
    let mut best: Option<((usize, bool), &str)> = None;
    for len in 4..=12.min(w.len() / 2) {
        for i in 0..=w.len() - len {
            let call = &w[i..i + len];
            if w.find(call) != Some(i) || as_callsign(call).as_deref() != Some(call) || (clicks && only_dots(call)) {
                continue;
            }
            let n = w.matches(call).count();
            if n < 2 {
                continue;
            }
            let last = w.rfind(call).unwrap_or(i) + len;
            let rank = (n * len, known(&w[..i]) && known(&w[last..]));
            // One copy misread (SQ5TKSQ5TKEEQ5TK) leaves its part Q5TK more
            // often than the call itself: the one in the database wins.
            let whole = |c: &str, part: &str| c.len() > part.len() && c.contains(part) && scp_known(c) == Some(true) && scp_known(part) == Some(false);
            if best.is_none_or(|b| whole(call, b.1) || (rank > b.0 && !whole(b.1, call))) {
                best = Some((rank, call));
            }
        }
    }
    if let Some((_, call)) = best {
        let mut out = Vec::new();
        for (k, gap) in w.split(call).enumerate() {
            if k > 0 {
                out.push(call.to_string());
            }
            if !gap.is_empty() {
                out.extend(run_gap(gap));
            }
        }
        return Some(out);
    }
    // One callsign: only known words before and after it, some of them
    // before. Of several readings the one in the call database, then one
    // without a four-letter suffix (SP5DNA K, not SP5DNAK), then the longest.
    let long_suffix = |c: &str| c.len() - c.rfind(|x: char| x.is_ascii_digit()).map_or(0, |p| p + 1) > 3;
    let mut one: Option<((bool, bool, usize), Vec<String>)> = None;
    for len in 4..=12.min(w.len()) {
        for i in 1..=w.len() - len {
            let call = &w[i..i + len];
            if as_callsign(call).as_deref() != Some(call) {
                continue;
            }
            let (Some(mut v), Some(after)) = (run_words(&w[..i]), run_words(&w[i + len..])) else { continue };
            let rank = (scp_known(call) == Some(true), !long_suffix(call), len);
            if one.as_ref().is_none_or(|o| rank > o.0) {
                v.push(call.to_string());
                v.extend(after);
                one = Some((rank, v));
            }
        }
    }
    one.map(|o| o.1)
}

/// Split a word that is not a callsign at the common words inside it, when
/// that yields a callsign: "CQRZ9LR" -> CQ RZ9LR, "NQDEOH2CIP" -> NQ DE OH2CIP,
/// "TESTIT9JYI" -> TEST IT9JYI. Other words are returned unchanged.
pub fn split_glued(w: &str) -> Vec<String> {
    if w.len() < 4 || as_callsign(w).is_some() {
        return vec![w.to_string()];
    }
    if let Some(v) = split_run(w) {
        return v;
    }
    if w.len() > MAX_LOOSE {
        return vec![w.to_string()];
    }
    for g in GLUE_WORDS {
        let mut from = 0;
        while let Some(p) = w[from..].find(g).map(|p| p + from) {
            let (a, b) = (&w[..p], &w[p + g.len()..]);
            let mut parts: Vec<String> = Vec::new();
            if !a.is_empty() {
                parts.extend(split_glued(a));
            }
            parts.push(g.to_string());
            if !b.is_empty() {
                parts.extend(split_glued(b));
            }
            if parts.iter().any(|x| as_callsign(x).is_some()) {
                return parts;
            }
            from = p + 1;
        }
    }
    vec![w.to_string()]
}

/// The last `n` characters of `text` for the screen, with the words of calls
/// sent without word spaces set apart.
pub fn readable_tail(text: &str, n: usize) -> String {
    let last = |s: &str| s.chars().skip(s.chars().count().saturating_sub(n)).collect::<String>();
    // A run cut in the middle would be split differently.
    let mut from = text.len();
    for (i, _) in text.char_indices().rev().take(n + MAX_WORD) {
        from = i;
    }
    let words: Vec<String> = text[from..]
        .split(' ')
        .flat_map(|w| if w.len() < 6 { vec![w.to_string()] } else { split_glued(w) })
        .collect();
    last(&words.join(" "))
}

/// True if one call is contained in the other (a glued-on or cut-off part).
/// The shorter one must still be a callsign of at least 3 characters.
fn overlaps(a: &str, b: &str) -> bool {
    let (s, l) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    s.len() >= 3 && s.len() < l.len() && l.contains(s)
}

/// True if two different callsigns share their first or last three
/// characters, or (for a call of at most four) their first two.
fn same_ends(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let pre = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let suf = a.iter().rev().zip(b.iter().rev()).take_while(|(x, y)| x == y).count();
    pre >= 3 || suf >= 3 || (pre >= 2 && a.len().min(b.len()) <= 4)
}

/// True if two callsigns differ by exactly one substituted, inserted or deleted character.
fn near(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len().abs_diff(b.len()) > 1 {
        return false;
    }
    let (s, l) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut i = 0;
    while i < s.len() && s[i] == l[i] {
        i += 1;
    }
    if i == s.len() {
        return s.len() != l.len(); // identical, or one trailing extra char
    }
    if s.len() == l.len() {
        s[i + 1..] == l[i + 1..]
    } else {
        s[i..] == l[i + 1..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callsigns() {
        for c in ["SP5ABC", "W1AW", "9A1A", "4X6TT", "3DA0RU", "E73A", "2E0ABC", "SP/DL1XYZ", "OK1RR/P"] {
            assert!(as_callsign(c).is_some(), "{c}");
        }
        for c in ["5NN", "73", "TU", "CQ", "TEST", "599", "ABC", "1234", "KO01KX", "JO90AB"] {
            assert!(as_callsign(c).is_none(), "{c}");
        }
    }

    #[test]
    fn spot_on_cq() {
        let mut t = CallTracker::default();
        let c = t.feed("CQ CQ DE SP5ABC SP5ABC K ", 0, 1000);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].call, "SP5ABC");
        assert!(c[0].cq);
        assert!(t.feed("CQ SP5ABC ", 10, 1000).is_empty());
        // A one-off misdecode of the same call is not spotted.
        assert!(t.feed("CQ SP5ABG SP5ABG SP5ABC ", 20, 1000).is_empty());
    }

    #[test]
    fn callers_are_not_cq() {
        let mut t = CallTracker::default();
        let mut got = Vec::new();
        for _ in 0..3 {
            got.extend(t.feed("CQ TEST LZ4A TEST LZ4A RV6HV 5NN 28 TU LZ4A TEST RV6HV 5NN 28 ", 0, 1000));
        }
        let lz = got.iter().find(|c| c.call == "LZ4A").expect("LZ4A spotted");
        assert!(lz.cq);
        let rv = got.iter().find(|c| c.call == "RV6HV").expect("RV6HV spotted");
        assert_eq!(got.iter().filter(|c| c.call == "RV6HV").count(), 1);
        assert!(!rv.cq, "a caller given a report is not CQ");
    }

    #[test]
    fn de_spot_corrected_to_cq() {
        let mut t = CallTracker::default();
        let mut got = t.feed("SP5ABC SP5ABC SP5ABC E ", 0, 1000);
        assert_eq!(got.len(), 1);
        assert!(!got[0].cq);
        got = t.feed("CQ TEST SP5ABC SP5ABC TEST CQ TEST SP5ABC TEST ", 10, 1000);
        assert_eq!(got.len(), 1);
        assert!(got[0].cq);
        assert!(t.feed("CQ TEST SP5ABC TEST ", 20, 1000).is_empty());
    }

    #[test]
    fn split_call() {
        let mut t = CallTracker::default();
        let c = t.feed("CQ CQ DE IZ2F ME IZ2F ME K ", 0, 1000);
        let calls: Vec<_> = c.iter().map(|c| c.call.as_str()).collect();
        assert_eq!(calls, ["IZ2FME"]);
        // ordinary words after a call are not glued on
        let mut t = CallTracker::default();
        let c = t.feed("CQ DE SP5A SP5A K ", 0, 1000);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].call, "SP5A");
    }

    #[test]
    fn glued_and_cut_calls() {
        assert!(as_callsign("5NN3T").is_none());
        // A fragment of TEST glued onto a known call is not spotted.
        let mut t = CallTracker::default();
        let c = t.feed("CQ TEST RC9A RC9A TEST RC9A TEST ", 0, 1000);
        assert_eq!(c.len(), 1);
        assert!(t.feed("CQ RC9ATEI RC9ATEI RC9ATEI ", 10, 1000).is_empty());
        // Nor is a call missing its last letters.
        let mut t = CallTracker::default();
        assert_eq!(t.feed("CQ DE IK1PMR IK1PMR IK1PMR K ", 0, 1000).len(), 1);
        assert!(t.feed("DE IK1P IK1P K ", 10, 1000).is_empty());
        assert!(overlaps("UA9CDC", "A9CDC"));
        assert!(!overlaps("SP5A", "SP5A"));
    }

    #[test]
    fn glued_words() {
        assert_eq!(split_glued("CQRZ9LR"), ["CQ", "RZ9LR"]);
        assert_eq!(split_glued("NQDEOH2CIP"), ["NQ", "DE", "OH2CIP"]);
        assert_eq!(split_glued("TESTIT9JYI"), ["TEST", "IT9JYI"]);
        assert_eq!(split_glued("YO4NFTEST"), ["YO4NF", "TEST"]);
        // Callsigns and words without a callsign inside stay as they are.
        assert_eq!(split_glued("DL1DE"), ["DL1DE"]);
        assert_eq!(split_glued("TESTING"), ["TESTING"]);
        let mut t = CallTracker::default();
        let c = t.feed("CQRZ9LR TEST CQRZ9LR TEST ", 0, 1000);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].call, "RZ9LR");
    }

    #[test]
    fn clicks_are_not_a_repeated_call() {
        for w in ["5H5H5H5H5H5H", "S55H5H5H5HS555H5H"] {
            assert!(!split_glued(w).iter().any(|p| as_callsign(p).is_some()), "{w}");
        }
        assert_eq!(split_glued("CQDES55HIS55HIK"), ["CQ", "DE", "S55HI", "S55HI", "K"]);
    }

    #[test]
    fn repeated_uncertain_readings_count() {
        let feed = |repeats, text: &str| {
            let mut t = CallTracker { repeats, ..Default::default() };
            let got = t.feed_conf(text, Some(&vec![0.4; text.len()]), 1, 1000);
            assert!(t.heard("SP5POT"));
            got.iter().map(|c| (c.call.clone(), c.cq)).collect::<Vec<_>>()
        };
        let cq = "CQ CQ CQ DE SP5POT SP5POT SP5POT K ";
        assert_eq!(feed(true, cq), [("SP5POT".to_string(), true)]);
        assert!(feed(false, cq).is_empty());
        assert!(feed(true, "CQ DE SP5POT K ").is_empty());
        assert!(feed(true, &"SP5POT ".repeat(9)).is_empty());
    }

    #[test]
    fn whole_call_without_spaces() {
        let run = "CQCQCQDESQ5TKSQ5TKSQ5TKPSEK";
        assert_eq!(split_glued(run), ["CQ", "CQ", "CQ", "DE", "SQ5TK", "SQ5TK", "SQ5TK", "PSE", "K"]);
        assert_eq!(split_glued("CQDE"), ["CQ", "DE"]);
        assert_eq!(split_glued("SQ5TKPSEK"), ["SQ5TK", "PSE", "K"]);
        assert_eq!(split_glued("CQCQDEOK1RR/POK1RR/PK"), ["CQ", "CQ", "DE", "OK1RR/P", "OK1RR/P", "K"]);
        assert_eq!(split_glued("CQCQDESP5DNAPSEK"), ["CQ", "CQ", "DE", "SP5DNA", "PSE", "K"]);
        assert_eq!(split_glued("CQCQDESP5DNAK"), ["CQ", "CQ", "DE", "SP5DNA", "K"]);
        // One copy misread: the other two still count.
        assert_eq!(split_glued("CQDESQ5TKSQHTKSQ5TKK"), ["CQ", "DE", "SQ5TK", "SQHTK", "SQ5TK", "K"]);
        // The pieces always add up to the word (the confidences rely on it).
        for w in [run, "QCQCQDESQ5TKSQ5TKSQ5TKPI", "TESTING", "ESQESTKSQ5TKEEQEITKPSEK", "NQDEOH2CIP", "SQ5TKSQ5TK"] {
            assert_eq!(split_glued(w).concat(), w);
        }
        // A callsign by chance in a long run of noise is not picked out.
        let noise = "T4E57FAHSDEZH0IDEIFAETSOC4T5352IJAUNETTJ";
        assert_eq!(split_glued(noise), [noise]);
        // Sent once, all in one run: spotted, as CQ.
        let mut t = CallTracker::default();
        let c = t.feed("CQCQCQDESQ5TKSQ5TKSQ5TKPSEK ", 0, 1000);
        assert_eq!(c.iter().map(|c| (c.call.as_str(), c.cq)).collect::<Vec<_>>(), [("SQ5TK", true)]);
        // An uncertain character spoils only the piece it is in.
        let mut t = CallTracker::default();
        let mut conf = vec![1.0; 28];
        conf[1] = 0.1;
        assert_eq!(t.feed_conf("CQCQCQDESQ5TKSQ5TKSQ5TKPSEK ", Some(&conf), 0, 1000).len(), 1);
    }

    #[test]
    fn cut_short_de() {
        // 2 m field test, 2026-12-25: the E of DE and one S were lost.
        assert_eq!(split_glued("CQCQCQD"), ["CQ", "CQ", "CQ", "D"]);
        assert_eq!(split_glued("CTCCQCQD"), ["CTC", "CQ", "CQ", "D"]);
        assert_eq!(split_glued("CQD"), ["CQD"]);
        assert_eq!(split_glued("CQTESTD"), ["CQTESTD"]);
        let calls = |text: &str| {
            let c = CallTracker::default().feed(text, 0, 1000);
            c.into_iter().map(|c| (c.call, c.cq)).collect::<Vec<_>>()
        };
        assert_eq!(calls("CQCQCQD SQ5TKSQ5TK EEQ5TKPSE K "), [("SQ5TK".to_string(), true)]);
        assert_eq!(calls("CQ CQ DI SQ5TK SQ5TK K "), [("SQ5TK".to_string(), true)]);
        // Without CQ before it, D says nothing; one reading is not enough.
        assert!(calls("EE D SQ5TK SQ5TK EE ").is_empty());
        assert!(calls("CQCQCQD SQ5TK EE ").is_empty());
    }

    #[test]
    fn chance_calls_in_noise() {
        // 2 m in Warsaw, 2026-12-26: 144012.4 kHz, 60 WPM, 6 dB.
        let noise = "E E E EE AUSE6 ?AI.T EE E E E EI9E UA??E8E I 151E .E?EYS 3CT 2S 2S E AW I6F 85IKD I 3 E ";
        let mut t = CallTracker::default();
        let got: Vec<_> = (0..6).flat_map(|_| t.feed(noise, 0, 1000)).collect();
        assert!(got.iter().any(|c| c.call == "EI9E"), "enough readings for a spot");
        assert!(!t.borne_out("EI9E"));
        assert!(like_noise(6.0, 60.0));
        // Ordinary signals are not asked for more, however weak or fast.
        assert!(!like_noise(6.0, 25.0) && !like_noise(20.0, 50.0));
        for text in ["CQ SP5ABC E E ", "E DE SP5ABC E ", "SP5ABC TEST ", "CQ DI SP5ABC ", "SP5ABC E SP5ABC E "] {
            let mut t = CallTracker::default();
            t.feed(text, 0, 1000);
            assert!(t.borne_out("SP5ABC"), "{text}");
        }
    }

    #[test]
    fn text_for_the_screen() {
        assert_eq!(readable_tail("E CQCQDESQ5TKSQ5TKPSE K ", 60), "E CQ CQ DE SQ5TK SQ5TK PSE K ");
        assert_eq!(readable_tail("CQCQDESQ5TKSQ5TKPSE K", 11), "SQ5TK PSE K");
        assert_eq!(readable_tail("TESTING  THIS", 40), "TESTING  THIS");
        assert_eq!(readable_tail("", 40), "");
    }

    #[test]
    fn same_ends_calls() {
        assert!(same_ends("BG0T", "BG0DLA"));
        assert!(same_ends("T4LM", "RU4LM"));
        assert!(same_ends("Z3U", "Z32TO"));
        assert!(!same_ends("DL1ABC", "DL5XYZ"));
        assert!(!same_ends("RK2M", "RC9A"));
    }

    #[test]
    fn near_calls() {
        assert!(near("W1AW", "W1AV"));
        assert!(near("W1AW", "W1AWW"));
        assert!(near("SP5ABC", "P5ABC"));
        assert!(!near("W1AW", "W2AV"));
        assert!(!near("W1AW", "W1AW"));
    }
}

