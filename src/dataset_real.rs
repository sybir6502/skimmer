//! Training data for the neural decoder from a real recording
//! (`skimmer dataset-real`): every channel is cut into transmissions and
//! labelled with what the Bayesian decoder read, keeping only those it read
//! with confidence. Same layout as `skimmer dataset`, except that the key
//! track is not known: `keys.u8` holds 255 (train_cw.py leaves those frames
//! out of the key loss).

use crate::analyzer::{Analyzer, Harvested};
use crate::bench::jstr;
use crate::dataset::f16_bits;
use crate::dsp::Ddc;
use anyhow::{Context, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub struct RealCfg {
    /// Width of the decoded band (Hz).
    pub span_hz: f64,
    /// Lowest confidence of any character of a kept transmission.
    pub min_conf: f32,
    pub min_snr: f32,
    /// RBN spots (`tools/rbn_log.py`) recorded at the same time: calls
    /// they confirm correct the decoder's misreads.
    pub rbn: Option<Rbn>,
}

/// Calls confirmed by at least two RBN skimmers, with every spot of them.
pub struct Rbn {
    spots: Vec<(String, f64, f64)>, // call, unix time, kHz
}

/// How near (kHz, s) an RBN spot must be to a transmission to label it.
const RBN_KHZ: f64 = 0.3;
const RBN_SECS: f64 = 300.0;

impl Rbn {
    pub fn load(path: &Path) -> Result<Rbn> {
        let text = std::fs::read(path).with_context(|| path.display().to_string())?;
        let text = String::from_utf8_lossy(&text);
        let re = regex::Regex::new(r"^([\d.]+)\tDX de (\S+?):?\s+([\d.]+)\s+(\S+)\s+CW\s").unwrap();
        let mut all = Vec::new();
        let mut spotters: std::collections::HashMap<String, std::collections::HashSet<String>> = Default::default();
        for line in text.lines() {
            if let Some(m) = re.captures(line) {
                let (t, sp, f, call) = (m[1].parse::<f64>()?, m[2].to_string(), m[3].parse::<f64>()?, m[4].to_string());
                spotters.entry(call.clone()).or_default().insert(sp);
                all.push((call, t, f));
            }
        }
        let spots: Vec<_> = all.into_iter().filter(|(c, _, _)| spotters[c].len() >= 2).collect();
        Ok(Rbn { spots })
    }

    /// Confirmed calls spotted near `khz` around unix time `t`.
    fn near(&self, t: f64, khz: f64) -> Vec<&str> {
        let mut v: Vec<&str> = self
            .spots
            .iter()
            .filter(|(_, ts, f)| (ts - t).abs() <= RBN_SECS && (f - khz).abs() <= RBN_KHZ)
            .map(|(c, _, _)| c.as_str())
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

/// Edit distance (insertions, deletions, substitutions).
fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut prev = row[0];
        row[0] = i;
        for j in 1..=b.len() {
            let cur = row[j];
            row[j] = (row[j] + 1).min(row[j - 1] + 1).min(prev + (a[i - 1] != b[j - 1]) as usize);
            prev = cur;
        }
    }
    row[b.len()]
}

/// The text with every word that is a near miss of one of `calls` (at most
/// two characters off, three or more long) replaced by that call, and
/// whether any of `calls` is in the result and whether a word was changed.
/// A word that is itself a known call stays: OK2PWX may answer OK2PXX.
fn correct(text: &str, calls: &[&str], known: &dyn Fn(&str) -> bool) -> (String, bool, bool) {
    let (mut found, mut changed) = (false, false);
    let words: Vec<String> = text
        .split(' ')
        .map(|w| {
            if calls.contains(&w) {
                found = true;
                return w.to_string();
            }
            if known(w) {
                return w.to_string();
            }
            let best = calls
                .iter()
                .filter(|c| w.len() >= 3 && w.chars().any(|ch| ch.is_ascii_digit()) && edit_distance(w, c) <= 2.min(c.len() / 3))
                .min_by_key(|c| edit_distance(w, c));
            match best {
                Some(c) => {
                    found = true;
                    changed = true;
                    c.to_string()
                }
                None => w.to_string(),
            }
        })
        .collect();
    (words.join(" "), found, changed)
}

/// Characters the network can output (train_cw.py `VOCAB`).
fn in_vocab(t: &str) -> bool {
    t.chars().all(|c| c == ' ' || c.is_ascii_uppercase() || c.is_ascii_digit() || c == '/' || c == '?')
}

/// Words of CW contacts and contests that may stand in a label.
const WORDS: &[&str] = &[
    "CQ", "TEST", "DE", "TU", "K", "KN", "R", "RR", "QRZ", "QRZ?", "?", "AGN", "73", "TNX", "GL", "BK", "NR",
    "UP", "5NN", "599", "ENN", "5NT", "EE", "QSL", "QRL?", "PSE", "UR", "RST", "OP", "GM", "GA", "GE", "FB",
    "XMAS", "ES", "VY", "HNY", "DR",
];

/// Lowest confidence of a report without a callsign.
const REPORT_CONF: f32 = 0.7;

/// A report, serial number or zone, digits possibly cut to letters (5NN 1T3).
fn is_number(w: &str) -> bool {
    w.len() <= 4 && w.chars().any(|c| c.is_ascii_digit()) && w.chars().all(|c| c.is_ascii_digit() || matches!(c, 'N' | 'T' | 'A' | 'E'))
}

/// A DOK, the district German stations send in their contests (P61).
fn is_dok(w: &str) -> bool {
    matches!(w.as_bytes(), [a, b, c] if a.is_ascii_uppercase() && b.is_ascii_digit() && c.is_ascii_digit())
}

/// A callsign in MASTER.SCP (with an optional /P, /M, /QRP or /digit).
fn is_known_call(w: &str, known: &dyn Fn(&str) -> bool) -> bool {
    let base = match w.split_once('/') {
        Some((a, b)) if b.len() <= 3 => a,
        Some((a, b)) => if a.len() <= 3 { b } else { a },
        None => w,
    };
    known(base)
}

fn in_scp(call: &str) -> bool {
    crate::spots::scp_known(call) == Some(true)
}

/// Worth training on: read with confidence, every word a known word, a
/// number or a known callsign, and at least one callsign or, read with more
/// confidence, a report with something after it (TU 5NN P01). Garbage the
/// decoder was sure of (AY4NNY23E3I) does not pass.
fn keep(h: &Harvested, cfg: &RealCfg, known: &dyn Fn(&str) -> bool) -> bool {
    if h.min_conf < cfg.min_conf || h.snr_db < cfg.min_snr || !in_vocab(&h.text) {
        return false;
    }
    let words: Vec<&str> = h.text.split(' ').collect();
    let report = words.iter().position(|w| matches!(*w, "5NN" | "599")).is_some_and(|i| i + 1 < words.len());
    (words.iter().any(|w| is_known_call(w, known)) || report && h.min_conf >= REPORT_CONF)
        && words.iter().all(|w| WORDS.contains(w) || is_number(w) || is_dok(w) || is_known_call(w, known))
}

/// With RBN: a transmission that holds (after correction) a call RBN
/// confirmed there and then is kept whatever the decoder's confidence, if
/// every other word is sensible: the hard cases the network should learn.
fn keep_rbn(text: &str, h: &Harvested, cfg: &RealCfg, calls: &[&str], known: &dyn Fn(&str) -> bool) -> bool {
    if h.snr_db < cfg.min_snr || !in_vocab(text) {
        return false;
    }
    let ok = |w: &str| calls.contains(&w) || WORDS.contains(&w) || is_number(w) || is_dok(w) || is_known_call(w, known);
    text.split(' ').all(ok)
}

struct Out {
    fw: BufWriter<File>,
    kw: BufWriter<File>,
    iw: BufWriter<File>,
    frames: usize,
    kept: usize,
    seen: usize,
    /// Kept only thanks to RBN: a call it confirmed, as read / corrected.
    by_rbn: usize,
    corrected: usize,
    /// `SKIMMER_HV_LOG=path`: every transmission with its verdict, for tuning the filter.
    rejected: Option<BufWriter<File>>,
}

impl Out {
    fn write(&mut self, an: &Analyzer, start_unix: f64, list: Vec<Harvested>, cfg: &RealCfg) -> Result<()> {
        for mut h in list {
            self.seen += 1;
            let khz = an.bin_freq(h.bin as f64) / 1e3;
            let unix = start_unix + h.frame as f64 / an.fr as f64;
            // 0: dropped, 1: kept as read, 2: kept with a call RBN confirmed, 3: and corrected by it
            let mut verdict = keep(&h, cfg, &in_scp) as u8;
            if let Some(rbn) = &cfg.rbn {
                let calls = rbn.near(unix, khz);
                let (text, found, changed) = correct(&h.text, &calls, &in_scp);
                if found && keep_rbn(&text, &h, cfg, &calls, &in_scp) {
                    verdict = if changed { 3 } else { verdict.max(2) };
                    h.text = text;
                }
            }
            if let Some(w) = self.rejected.as_mut() {
                let _ = writeln!(w, "{verdict}\t{:.3}\t{:.1}\t{:.1}\t{:.2}\t{}", h.min_conf, h.snr_db, h.wpm, khz, h.text);
            }
            if verdict == 0 {
                continue;
            }
            match verdict {
                2 => self.by_rbn += 1,
                3 => self.corrected += 1,
                _ => {}
            }
            for v in &h.features {
                for z in v {
                    self.fw.write_all(&f16_bits(z.re).to_le_bytes())?;
                    self.fw.write_all(&f16_bits(z.im).to_le_bytes())?;
                }
            }
            let n = h.features.len();
            self.kw.write_all(&vec![255u8; n])?;
            writeln!(
                self.iw,
                "{{\"id\": {}, \"frame\": {}, \"frames\": {}, \"text\": {}, \"fr\": {:.4}, \"snr_db\": {:.1}, \"wpm\": {:.1}, \"conf\": {:.3}, \"freq_khz\": {:.2}, \"unix\": {:.1}, \"real\": true, \"label\": {}}}",
                self.kept,
                self.frames,
                n,
                jstr(&h.text),
                an.fr,
                h.snr_db,
                h.wpm,
                h.min_conf,
                khz,
                unix,
                ["\"none\"", "\"bayes\"", "\"rbn\"", "\"rbn_corrected\""][verdict as usize]
            )?;
            self.frames += n;
            self.kept += 1;
        }
        Ok(())
    }
}

pub fn run(file: &Path, out: &Path, cfg: &RealCfg) -> Result<()> {
    let meta = crate::record::read_meta(file)?
        .with_context(|| format!("{}: no .meta beside the recording", file.display()))?;
    std::fs::create_dir_all(out).with_context(|| out.display().to_string())?;
    let mut o = Out {
        fw: BufWriter::new(File::create(out.join("features.f16"))?),
        kw: BufWriter::new(File::create(out.join("keys.u8"))?),
        iw: BufWriter::new(File::create(out.join("index.jsonl"))?),
        frames: 0,
        kept: 0,
        seen: 0,
        by_rbn: 0,
        corrected: 0,
        rejected: std::env::var_os("SKIMMER_HV_LOG").and_then(|p| File::create(p).ok()).map(BufWriter::new),
    };
    anyhow::ensure!(crate::spots::scp_known("X").is_some(), "dataset-real needs --scp MASTER.SCP (labels are checked against it)");
    crate::analyzer::set_bayes(true);
    let decim = (meta.rate / cfg.span_hz).round().max(1.0) as usize;
    let mut ddc = Ddc::new(meta.rate, 0.0, decim);
    let mut an = Analyzer::new(ddc.out_rate, meta.center_hz);
    an.harvest = true;
    let start_unix = meta.start_unix.unwrap_or(0.0);
    let mut r = BufReader::with_capacity(1 << 20, File::open(file).with_context(|| file.display().to_string())?);
    let mut bytes = vec![0u8; 1 << 20];
    let mut have = 0;
    let (mut iq, mut bb) = (Vec::new(), Vec::new());
    let mut samples = 0u64;
    let mut next_report = 0.0;
    loop {
        let n = r.read(&mut bytes[have..])?;
        if n == 0 {
            break;
        }
        have += n;
        iq.clear();
        let used = meta.format.convert(&bytes[..have], &mut iq);
        bytes.copy_within(used..have, 0);
        have -= used;
        samples += iq.len() as u64;
        bb.clear();
        ddc.process(&iq, &mut bb);
        an.process(&bb);
        an.spots_out.clear();
        an.wf_out.clear();
        let list = std::mem::take(&mut an.harvested);
        o.write(&an, start_unix, list, cfg)?;
        let t = samples as f64 / meta.rate;
        if t >= next_report {
            eprintln!("{:.0} min: {} transmissions, {} kept", t / 60.0, o.seen, o.kept);
            next_report += 300.0;
        }
    }
    an.finish();
    let list = std::mem::take(&mut an.harvested);
    o.write(&an, start_unix, list, cfg)?;
    o.fw.flush()?;
    o.kw.flush()?;
    o.iw.flush()?;
    if let Some(w) = o.rejected.as_mut() {
        w.flush()?;
    }
    std::fs::write(
        out.join("meta.json"),
        "{\"features\": \"float16 LE, 6 per frame: re/im of bins b-1, b, b+1 over noise amplitude, capped at 18 dB\", \"keys\": \"u8 per frame, 255 = unknown (real recording)\", \"index\": \"index.jsonl, one line per transmission, text read by the Bayesian decoder\"}\n",
    )?;
    eprintln!("done: {} transmissions, {} kept ({} frames)", o.seen, o.kept, o.frames);
    if cfg.rbn.is_some() {
        eprintln!("of them thanks to RBN: {} with a confirmed call, {} corrected", o.by_rbn, o.corrected);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_only_confident_words() {
        let known = |c: &str| ["SP5XYZ", "UP0L"].contains(&c);
        let keep = |h: &Harvested, cfg: &RealCfg| keep(h, cfg, &known);
        let cfg = RealCfg { span_hz: 60e3, min_conf: 0.9, min_snr: 6.0, rbn: None };
        let h = |text: &str, c: f32, snr: f32| Harvested {
            features: Vec::new(),
            text: text.into(),
            min_conf: c,
            frame: 0,
            bin: 0,
            snr_db: snr,
            wpm: 25.0,
        };
        assert!(keep(&h("CQ SP5XYZ", 0.95, 20.0), &cfg));
        assert!(!keep(&h("CQ SP5XYZ", 0.6, 20.0), &cfg));
        assert!(!keep(&h("CQ SP5XYZ", 0.95, 3.0), &cfg));
        assert!(!keep(&h("E T I", 0.99, 20.0), &cfg));
        assert!(!keep(&h("TU =", 0.99, 20.0), &cfg));
        assert!(!keep(&h("AY4NNY23E3I", 0.99, 20.0), &cfg));
        assert!(keep(&h("TEST UP0L", 0.99, 20.0), &cfg));
        assert!(keep(&h("5NN 1T3 TU SP5XYZ/P", 0.99, 20.0), &cfg));
        assert!(!keep(&h("CQ TEST", 0.99, 20.0), &cfg)); // no callsign
        let cfg = RealCfg { min_conf: 0.5, ..cfg };
        assert!(keep(&h("TU 5NN P01", 0.8, 20.0), &cfg)); // a report with a DOK
        assert!(!keep(&h("TU 5NN P01", 0.6, 20.0), &cfg));
        assert!(!keep(&h("TU 5NN", 0.8, 20.0), &cfg));
    }

    #[test]
    fn rbn_corrects_near_misses_only() {
        let calls = ["OY1CT", "W2ILL"];
        let known = |c: &str| c == "W2ILA";
        assert_eq!(correct("W2ILL W2ILA", &calls, &known), ("W2ILL W2ILA".into(), true, false)); // another station
        assert_eq!(correct("CQ DE OY1CI OY1CT K", &calls, &known), ("CQ DE OY1CT OY1CT K".into(), true, true));
        assert_eq!(correct("CQ W2IL W2ILL", &calls, &known), ("CQ W2ILL W2ILL".into(), true, true));
        // too far, or no digit: left alone
        assert_eq!(correct("CQ DE UA1AB K", &calls, &known), ("CQ DE UA1AB K".into(), false, false));
        assert_eq!(correct("TEST", &calls, &known), ("TEST".into(), false, false));
        assert_eq!(edit_distance("OY1CT", "OY1CI"), 1);
    }
}
