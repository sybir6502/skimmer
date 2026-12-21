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
        })
    }

    pub fn write(&mut self, samples: &[Complex32]) -> std::io::Result<()> {
        if !self.started {
            // The first block arrived just now: its first sample is older by its length.
            let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
            let start = self.start_unix.unwrap_or(now - samples.len() as f64 / self.rate);
            std::fs::write(
                &self.meta,
                format!(
                    "# skimmer recording\nformat = cs16\nrate = {}\ncenter_hz = {}\nstart_unix = {:.3}\n",
                    self.rate, self.center_hz, start
                ),
            )?;
            self.started = true;
        }
        self.buf.clear();
        for s in samples {
            let i = (s.re * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            let q = (s.im * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            self.buf.extend_from_slice(&i.to_le_bytes());
            self.buf.extend_from_slice(&q.to_le_bytes());
        }
        self.w.write_all(&self.buf)
    }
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
    let mp = meta_path(path);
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
}
