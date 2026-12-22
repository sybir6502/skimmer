//! Recording of the input samples for later playback.
//!
//! Samples go to the file as cs16 (interleaved signed 16-bit I/Q). Beside it,
//! `<file>.meta` holds `key = value` lines: format, rate, the RF frequency of
//! 0 Hz, and the Unix time of the first sample. When such a file is played
//! back with `--source file`, the meta file sets format, rate and centre, and
//! spot times follow the position in the recording.

use anyhow::{Context, Result};
use num_complex::Complex32;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Recorder {
    w: BufWriter<File>,
    meta: PathBuf,
    rate: f64,
    center_hz: f64,
    started: bool,
    /// Unix time of the first sample when known (playback of a recording);
    /// otherwise taken from the clock when the first block arrives.
    start_unix: Option<f64>,
    buf: Vec<u8>,
    /// Split mode: the directory that gets a new file every `secs` seconds,
    /// at multiples of `secs` in UTC (hourly files start on the hour).
    split: Option<(PathBuf, f64)>,
    /// Unix time of the next sample to be written, and of the next split.
    t: f64,
    next_split: f64,
}

pub fn meta_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".meta");
    PathBuf::from(s)
}

impl Recorder {
    pub fn create(path: &Path, rate: f64, center_hz: f64, start_unix: Option<f64>) -> Result<Recorder> {
        let f = File::create(path).with_context(|| path.display().to_string())?;
        Ok(Recorder {
            w: BufWriter::with_capacity(1 << 20, f),
            meta: meta_path(path),
            rate,
            center_hz,
            started: false,
            start_unix,
            buf: Vec::new(),
            split: None,
            t: 0.0,
            next_split: f64::INFINITY,
        })
    }

    /// Record into directory `dir`, starting a new file `iq_YYYYMMDD_HHMMSS.cs16`
    /// every `secs` seconds; the first file is opened when samples arrive.
    pub fn create_split(dir: &Path, secs: f64, rate: f64, center_hz: f64, start_unix: Option<f64>) -> Result<Recorder> {
        anyhow::ensure!(dir.is_dir(), "{}: not a directory (--record-split records into a directory)", dir.display());
        anyhow::ensure!(secs >= 10.0, "--record-split: at least 10 seconds");
        // A placeholder writer until the first file is opened.
        let f = File::create("/dev/null").or_else(|_| File::create(dir.join(".skimmer-rec")))?;
        Ok(Recorder {
            w: BufWriter::with_capacity(1 << 20, f),
            meta: PathBuf::new(),
            rate,
            center_hz,
            started: false,
            start_unix,
            buf: Vec::new(),
            split: Some((dir.to_path_buf(), secs)),
            t: 0.0,
            next_split: f64::INFINITY,
        })
    }

    fn write_meta(&self, start: f64) -> std::io::Result<()> {
        std::fs::write(
            &self.meta,
            format!(
                "# skimmer recording\nformat = cs16\nrate = {}\ncenter_hz = {}\nstart_unix = {:.3}\n",
                self.rate, self.center_hz, start
            ),
        )
    }

    /// Split mode: close the current file and start one at time `t`.
    fn open_split(&mut self, t: f64) -> std::io::Result<()> {
        let Some((dir, secs)) = self.split.clone() else { return Ok(()) };
        self.w.flush()?;
        let path = dir.join(format!("iq_{}.cs16", utc_stamp(t)));
        self.w = BufWriter::with_capacity(1 << 20, File::create(&path)?);
        self.meta = meta_path(&path);
        self.write_meta(t)?;
        self.next_split = ((t + 0.5) / secs).floor() * secs + secs;
        Ok(())
    }

    pub fn write(&mut self, samples: &[Complex32]) -> std::io::Result<()> {
        if !self.started {
            // The first block arrived just now: its first sample is older by its length.
            let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
            let start = self.start_unix.unwrap_or(now - samples.len() as f64 / self.rate);
            self.t = start;
            if self.split.is_some() {
                self.open_split(start)?;
            } else {
                self.write_meta(start)?;
            }
            self.started = true;
        }
        let mut rest = samples;
        while !rest.is_empty() {
            let n = if self.next_split.is_finite() {
                (((self.next_split - self.t) * self.rate).ceil().max(1.0) as usize).min(rest.len())
            } else {
                rest.len()
            };
            self.buf.clear();
            for s in &rest[..n] {
                let i = (s.re * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                let q = (s.im * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                self.buf.extend_from_slice(&i.to_le_bytes());
                self.buf.extend_from_slice(&q.to_le_bytes());
            }
            self.w.write_all(&self.buf)?;
            self.t += n as f64 / self.rate;
            rest = &rest[n..];
            if self.t >= self.next_split - 0.5 / self.rate {
                self.open_split(self.next_split)?;
            }
        }
        Ok(())
    }
}

/// UTC time as YYYYMMDD_HHMMSS.
fn utc_stamp(t: f64) -> String {
    let s = t.round() as i64;
    let (days, sod) = (s.div_euclid(86400), s.rem_euclid(86400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}{m:02}{d:02}_{:02}{:02}{:02}", sod / 3600, sod % 3600 / 60, sod % 60)
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.w.flush();
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    pub format: crate::source::SampleFormat,
    pub rate: f64,
    pub center_hz: f64,
    pub start_unix: Option<f64>,
}

/// Read `<path>.meta` if it exists.
pub fn read_meta(path: &Path) -> Result<Option<Meta>> {
    use clap::ValueEnum;
    let mut mp = meta_path(path);
    // A compressed recording (x.cs16.zst) keeps the meta file of the original (x.cs16.meta).
    if !mp.exists() && path.extension().is_some_and(|e| e == "zst") {
        mp = meta_path(&path.with_extension(""));
    }
    let text = match std::fs::read_to_string(&mp) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| mp.display().to_string()),
    };
    let pairs = crate::config::parse(&text).map_err(|e| anyhow::anyhow!("{}: {e}", mp.display()))?;
    let get = |k: &str| pairs.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str());
    let num = |k: &str| -> Result<f64> {
        get(k)
            .ok_or_else(|| anyhow::anyhow!("{}: missing {k}", mp.display()))?
            .parse()
            .with_context(|| format!("{}: {k}", mp.display()))
    };
    let format = crate::source::SampleFormat::from_str(get("format").unwrap_or("cs16"), true)
        .map_err(|e| anyhow::anyhow!("{}: format: {e}", mp.display()))?;
    Ok(Some(Meta {
        format,
        rate: num("rate")?,
        center_hz: num("center-hz")?,
        start_unix: get("start-unix").and_then(|v| v.parse().ok()),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_and_reads_back() {
        let dir = std::env::temp_dir().join(format!("skimmer-rec-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.iq");
        {
            let mut r = Recorder::create(&p, 96_000.0, 7_028_000.0, None).unwrap();
            r.write(&[Complex32::new(0.5, -0.25), Complex32::new(-1.0, 1.0)]).unwrap();
        }
        let b = std::fs::read(&p).unwrap();
        assert_eq!(b.len(), 8);
        assert_eq!(i16::from_le_bytes([b[0], b[1]]), 16384);
        assert_eq!(i16::from_le_bytes([b[2], b[3]]), -8192);
        assert_eq!(i16::from_le_bytes([b[6], b[7]]), 32767);
        let m = read_meta(&p).unwrap().unwrap();
        assert_eq!(m.format, crate::source::SampleFormat::Cs16);
        assert_eq!(m.rate, 96_000.0);
        assert_eq!(m.center_hz, 7_028_000.0);
        assert!(m.start_unix.unwrap() > 1.7e9);
        assert!(read_meta(&dir.join("none.iq")).unwrap().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn splits_on_the_boundary() {
        assert_eq!(utc_stamp(1_797_984_000.0), "20261223_000000");
        let dir = std::env::temp_dir().join(format!("skimmer-split-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        {
            // 1 kHz, files of 10 s, starting 2.5 s before a boundary.
            let mut r = Recorder::create_split(&dir, 10.0, 1000.0, 7e6, Some(1_797_983_997.5)).unwrap();
            let block = vec![Complex32::new(0.1, 0.1); 700];
            for _ in 0..20 {
                r.write(&block).unwrap(); // 14 s in all
            }
        }
        let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, ["iq_20261222_235958.cs16", "iq_20261222_235958.cs16.meta", "iq_20261223_000000.cs16", "iq_20261223_000000.cs16.meta", "iq_20261223_000010.cs16", "iq_20261223_000010.cs16.meta"]);
        let len = |n: &str| std::fs::metadata(dir.join(n)).unwrap().len() / 4;
        assert_eq!(len("iq_20261222_235958.cs16"), 2500);
        assert_eq!(len("iq_20261223_000000.cs16"), 10000);
        assert_eq!(len("iq_20261223_000010.cs16"), 1500);
        let m = read_meta(&dir.join("iq_20261223_000010.cs16")).unwrap().unwrap();
        assert!((m.start_unix.unwrap() - 1_797_984_010.0).abs() < 1e-3);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
