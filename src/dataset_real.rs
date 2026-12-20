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
}

/// Characters the network can output (train_cw.py `VOCAB`).
fn in_vocab(t: &str) -> bool {
    t.chars().all(|c| c == ' ' || c.is_ascii_uppercase() || c.is_ascii_digit() || c == '/' || c == '?')
}

/// Words of CW contacts and contests that may stand in a label.
const WORDS: &[&str] = &[
    "CQ", "TEST", "DE", "TU", "K", "KN", "R", "RR", "QRZ", "QRZ?", "?", "AGN", "73", "TNX", "GL", "BK", "NR",
    "UP", "5NN", "599", "ENN", "5NT", "EE", "QSL", "QRL?", "PSE", "UR", "RST", "OP", "GM", "GA", "GE", "FB",
];

/// A report, serial number or zone, digits possibly cut to letters (5NN 1T3).
fn is_number(w: &str) -> bool {
    w.len() <= 4 && w.chars().any(|c| c.is_ascii_digit()) && w.chars().all(|c| c.is_ascii_digit() || matches!(c, 'N' | 'T' | 'A' | 'E'))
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
/// number or a known callsign, and at least one callsign. Garbage the
/// decoder was sure of (AY4NNY23E3I) does not pass.
fn keep(h: &Harvested, cfg: &RealCfg, known: &dyn Fn(&str) -> bool) -> bool {
    if h.min_conf < cfg.min_conf || h.snr_db < cfg.min_snr || !in_vocab(&h.text) {
        return false;
    }
    let words: Vec<&str> = h.text.split(' ').collect();
    words.iter().any(|w| is_known_call(w, known)) && words.iter().all(|w| WORDS.contains(w) || is_number(w) || is_known_call(w, known))
}

struct Out {
    fw: BufWriter<File>,
    kw: BufWriter<File>,
    iw: BufWriter<File>,
    frames: usize,
    kept: usize,
    seen: usize,
    /// `SKIMMER_HV_LOG=path`: every transmission with its verdict, for tuning the filter.
    rejected: Option<BufWriter<File>>,
}

impl Out {
    fn write(&mut self, an: &Analyzer, start_unix: f64, list: Vec<Harvested>, cfg: &RealCfg) -> Result<()> {
        for h in list {
            self.seen += 1;
            if let Some(w) = self.rejected.as_mut() {
                let _ = writeln!(w, "{}\t{:.3}\t{:.1}\t{:.1}\t{:.2}\t{}", keep(&h, cfg, &in_scp) as u8, h.min_conf, h.snr_db, h.wpm, an.bin_freq(h.bin as f64) / 1e3, h.text);
            }
            if !keep(&h, cfg, &in_scp) {
                continue;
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
                "{{\"id\": {}, \"frame\": {}, \"frames\": {}, \"text\": {}, \"fr\": {:.4}, \"snr_db\": {:.1}, \"wpm\": {:.1}, \"conf\": {:.3}, \"freq_khz\": {:.2}, \"unix\": {:.1}, \"real\": true}}",
                self.kept,
                self.frames,
                n,
                jstr(&h.text),
                an.fr,
                h.snr_db,
                h.wpm,
                h.min_conf,
                an.bin_freq(h.bin as f64) / 1e3,
                start_unix + h.frame as f64 / an.fr as f64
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_only_confident_words() {
        let known = |c: &str| ["SP5XYZ", "UP0L"].contains(&c);
        let keep = |h: &Harvested, cfg: &RealCfg| keep(h, cfg, &known);
        let cfg = RealCfg { span_hz: 60e3, min_conf: 0.9, min_snr: 6.0 };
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
    }
}
