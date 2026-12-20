//! Training data for a neural CW decoder.
//!
//! Each example is one transmission with known text, optionally with other
//! stations nearby, passed through the same FFT analyzer as live reception.
//! For every analysis frame the example stores the complex values of the
//! three bins around the station (the decoder's own input), divided by the
//! noise amplitude, and whether the station's key was down.
//!
//! Output directory:
//! - `features.f16`: little-endian float16, 6 values per frame
//!   (re, im of bins b-1, b, b+1)
//! - `keys.u8`: one byte per frame, 1 = key down
//! - `index.jsonl`: one line per example (first frame, frame count, text, conditions)
//! - `meta.json`: layout description

use crate::analyzer::Analyzer;
use crate::bench::{jstr, random_call, random_impair, random_text};
use crate::i18n::{tf, M};
use crate::siggen::{Rng, Station, Synth};
use anyhow::{Context, Result};
use num_complex::Complex32;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub struct DatasetCfg {
    pub count: usize,
    pub snr: (f64, f64),
    pub wpm: (f64, f64),
    pub seed: u64,
    pub threads: usize,
}

struct Example {
    id: usize,
    features: Vec<u8>,
    keys: Vec<u8>,
    meta: String,
}

const WORDS: &[&str] = &[
    "CQ", "DE", "TU", "K", "KN", "BK", "R", "RR", "5NN", "599", "579", "TEST", "UR", "RST", "NAME", "QTH",
    "OP", "HR", "FB", "GM", "GA", "GE", "73", "TNX", "PSE", "AGN", "QSL", "ES", "WX", "ANT", "RIG", "PWR",
    "W", "?", "QRZ", "UP", "DX", "NR", "CFM", "SRI", "HI", "OM", "DR", "VY", "GL",
];

fn random_words(rng: &mut Rng) -> String {
    let n = 3 + rng.below(5);
    let mut w = Vec::new();
    for _ in 0..n {
        let s = match rng.below(10) {
            0..=4 => WORDS[rng.below(WORDS.len())].to_string(),
            5..=6 => random_call(rng),
            7 => format!("{}", rng.below(1000)),
            _ => {
                // random group: letters and digits, no language to learn from
                let len = 2 + rng.below(4);
                (0..len)
                    .map(|_| b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/"[rng.below(37)] as char)
                    .collect()
            }
        };
        w.push(s);
    }
    w.join(" ")
}

pub(crate) fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let x = x.abs();
    if x.is_nan() {
        return sign | 0x7e00;
    }
    if x >= 65504.0 {
        return sign | 0x7bff; // clamp to the largest finite value
    }
    if x < 6.1e-5 {
        // subnormal range: units of 2^-24
        return sign | (x * 16_777_216.0).round() as u16;
    }
    let e = ((x.to_bits() >> 23) & 0xff) as i32 - 127 + 15;
    let m = x.to_bits() & 0x7f_ffff;
    let mut h = ((e as u32) << 10) | (m >> 13);
    // round to nearest, ties to even
    let rest = m & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

fn make(cfg: &DatasetCfg, id: usize) -> Example {
    let mut rng = Rng::new(cfg.seed.wrapping_mul(7919).wrapping_add(id as u64));
    let fs = if rng.chance(0.5) { 6000.0 } else { 6250.0 };
    let warm = 3.0;
    let f = rng.range(-1200.0, 1200.0);
    let call = random_call(&mut rng);
    let text = if rng.chance(0.55) { random_text(&mut rng, &call) } else { random_words(&mut rng) };
    let imp = random_impair(&mut rng, cfg.wpm);
    let snr = rng.range(cfg.snr.0, cfg.snr.1);
    let mut stations = vec![Station {
        jitter: imp.jitter,
        qsb_db: imp.qsb_db,
        char_gap: imp.char_gap,
        once: true,
        start_s: warm + rng.range(0.3, 0.8),
        ..Station::new(f, imp.wpm, snr, &text)
    }];
    let k = [0, 0, 1, 1, 2][rng.below(5)];
    for _ in 0..k {
        let side = if rng.chance(0.5) { 1.0 } else { -1.0 };
        let g = (f + side * rng.range(80.0, 600.0)).clamp(-2300.0, 2300.0);
        let c = random_call(&mut rng);
        let other = random_impair(&mut rng, cfg.wpm);
        stations.push(Station {
            jitter: other.jitter,
            qsb_db: other.qsb_db,
            char_gap: other.char_gap,
            ..Station::new(g, other.wpm, rng.range(-3.0, 30.0), &random_text(&mut rng, &c))
        });
    }
    let mut synth = Synth::new(&stations, fs, 0.0, warm + 120.0, 0.1, rng.0);
    let end = synth.last_mark_end(0) + rng.range(0.4, 1.0);
    let mut an = Analyzer::new(fs, 0.0);
    let bin = an.bin_of(f);
    an.tap = Some(crate::analyzer::Tap { bin, frames: Vec::new(), centers: Vec::new() });
    let total = (end * fs) as usize;
    let mut buf = Vec::with_capacity(4096);
    let mut done = 0;
    while done < total {
        buf.clear();
        let m = (total - done).min(4096);
        for _ in 0..m {
            let (re, im) = synth.next();
            buf.push(Complex32::new(re as f32, im as f32));
        }
        an.process(&buf);
        an.spots_out.clear();
        done += m;
    }
    let tap = an.tap.take().unwrap();
    let mut features = Vec::new();
    let mut keys = Vec::new();
    for (v, &c) in tap.frames.iter().zip(&tap.centers) {
        let t = c as f64 / fs;
        if t < warm {
            continue;
        }
        for z in v {
            features.extend_from_slice(&f16_bits(z.re).to_le_bytes());
            features.extend_from_slice(&f16_bits(z.im).to_le_bytes());
        }
        keys.push(u8::from(synth.keyed(0, t)));
    }
    let mut meta = String::new();
    let _ = write!(
        meta,
        "\"text\": {}, \"fr\": {:.4}, \"snr_db\": {:.2}, \"wpm\": {:.1}, \"jitter\": {:.3}, \"qsb_db\": {:.1}, \"char_gap\": {:.2}, \"offset_hz\": {:.1}, \"interferers\": {}",
        jstr(&synth.sent()[0]),
        an.fr,
        snr,
        imp.wpm,
        imp.jitter,
        imp.qsb_db,
        imp.char_gap,
        f - an.bin_freq(bin as f64),
        k
    );
    Example { id, features, keys, meta }
}

pub fn run(cfg: &DatasetCfg, out: &Path) -> Result<()> {
    std::fs::create_dir_all(out).with_context(|| out.display().to_string())?;
    let mut fw = BufWriter::new(File::create(out.join("features.f16"))?);
    let mut kw = BufWriter::new(File::create(out.join("keys.u8"))?);
    let mut iw = BufWriter::new(File::create(out.join("index.jsonl"))?);
    let threads = cfg.threads.max(1);
    let (tx, rx) = crossbeam_channel::bounded::<Example>(threads * 4);
    let mut frames = 0usize;
    std::thread::scope(|sc| -> Result<()> {
        for t in 0..threads {
            let tx = tx.clone();
            sc.spawn(move || {
                for id in (t..cfg.count).step_by(threads) {
                    if tx.send(make(cfg, id)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for (n, ex) in rx.iter().enumerate() {
            let nf = ex.keys.len();
            fw.write_all(&ex.features)?;
            kw.write_all(&ex.keys)?;
            writeln!(iw, "{{\"id\": {}, \"frame\": {}, \"frames\": {}, {}}}", ex.id, frames, nf, ex.meta)?;
            frames += nf;
            if (n + 1) % 500 == 0 || n + 1 == cfg.count {
                eprintln!("{}", tf(M::DatasetProgress, &[&(n + 1), &cfg.count]));
            }
        }
        Ok(())
    })?;
    fw.flush()?;
    kw.flush()?;
    iw.flush()?;
    let meta = format!(
        "{{\n  \"version\": 1,\n  \"count\": {},\n  \"frames\": {},\n  \"seed\": {},\n  \"features\": 6,\n  \"dtype\": \"float16\",\n  \"layout\": \"per frame: re, im of FFT bins b-1, b, b+1 around the station, phase-compensated, divided by the noise amplitude of bin b\",\n  \"keys\": \"uint8 per frame, 1 = key down\",\n  \"bin_hz\": \"fs / n with n = 128: 46.875 (fr 375) or 48.828 (fr 390.625); see fr in index.jsonl\",\n  \"charset\": \"A-Z 0-9 / ? and space\"\n}}\n",
        cfg.count, frames, cfg.seed
    );
    std::fs::write(out.join("meta.json"), meta)?;
    eprintln!("{}", tf(M::DatasetDone, &[&cfg.count, &frames, &out.display()]));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        assert_eq!(f16_bits(0.0), 0);
        assert_eq!(f16_bits(1.0), 0x3c00);
        assert_eq!(f16_bits(-2.0), 0xc000);
        assert_eq!(f16_bits(0.5), 0x3800);
        assert_eq!(f16_bits(65504.0), 0x7bff);
        assert_eq!(f16_bits(1e9), 0x7bff);
        assert_eq!(f16_bits(1.0 / 3.0), 0x3555);
    }

    #[test]
    fn example_has_keyed_frames() {
        let cfg = DatasetCfg { count: 1, snr: (20.0, 20.0), wpm: (25.0, 25.0), seed: 3, threads: 1 };
        let ex = make(&cfg, 0);
        assert_eq!(ex.features.len(), ex.keys.len() * 12);
        let on = ex.keys.iter().filter(|&&k| k == 1).count();
        assert!(on > 20 && on < ex.keys.len() / 2, "{on} of {}", ex.keys.len());
        assert_eq!(ex.keys[0], 0, "leading silence");
    }
}
