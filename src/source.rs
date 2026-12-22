//! IQ sample sources: HackRF (via hackrf_transfer), Hermes Lite 2 (UDP), file, stdin.

use crate::i18n::{t, tf, M};
use anyhow::{Context, Result};
use clap::ValueEnum;
use num_complex::Complex32;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SampleFormat {
    /// signed 8-bit interleaved I/Q (HackRF)
    S8,
    /// unsigned 8-bit interleaved I/Q (RTL-SDR)
    U8,
    /// signed 16-bit little-endian I/Q
    Cs16,
    /// 32-bit float little-endian I/Q
    Cf32,
    /// signed 16-bit little-endian mono audio (real samples)
    S16mono,
}

impl SampleFormat {
    pub fn bytes_per_sample(self) -> usize {
        match self {
            SampleFormat::S8 | SampleFormat::U8 | SampleFormat::S16mono => 2,
            SampleFormat::Cs16 => 4,
            SampleFormat::Cf32 => 8,
        }
    }

    /// Convert whole samples from `bytes`; returns the number of bytes consumed.
    pub fn convert(self, bytes: &[u8], out: &mut Vec<Complex32>) -> usize {
        let bps = self.bytes_per_sample();
        let n = bytes.len() / bps;
        out.reserve(n);
        match self {
            SampleFormat::S8 => {
                for c in bytes[..n * 2].as_chunks::<2>().0 {
                    out.push(Complex32::new(c[0] as i8 as f32 / 128.0, c[1] as i8 as f32 / 128.0));
                }
            }
            SampleFormat::U8 => {
                for c in bytes[..n * 2].as_chunks::<2>().0 {
                    out.push(Complex32::new(
                        (c[0] as f32 - 127.5) / 127.5,
                        (c[1] as f32 - 127.5) / 127.5,
                    ));
                }
            }
            SampleFormat::Cs16 => {
                for c in bytes[..n * 4].as_chunks::<4>().0 {
                    let i = i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0;
                    let q = i16::from_le_bytes([c[2], c[3]]) as f32 / 32768.0;
                    out.push(Complex32::new(i, q));
                }
            }
            SampleFormat::S16mono => {
                for c in bytes[..n * 2].as_chunks::<2>().0 {
                    out.push(Complex32::new(i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0, 0.0));
                }
            }
            SampleFormat::Cf32 => {
                for c in bytes[..n * 8].as_chunks::<8>().0 {
                    let i = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let q = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                    out.push(Complex32::new(i, q));
                }
            }
        }
        n * bps
    }
}

#[derive(Clone, Debug)]
pub enum SourceKind {
    Hackrf { lna: u32, vga: u32, amp: bool },
    /// SDRplay RSP1 and clones through `miri_sdr` (libmirisdr-4). Total gain in dB, 0..=102.
    Rsp1 { gain: f32 },
    /// RTL2832U dongles through `rtl_sdr`. Gain in dB (0 = automatic), direct
    /// sampling mode 0/1/2, and the LO of an optional upconverter in Hz.
    RtlSdr { gain: f32, direct: u8, upconverter_hz: f64 },
    /// Audio from a transceiver through `arecord` (48 kHz mono), with optional
    /// CAT control for the dial frequency and mode.
    Audio { device: String, cat: Option<String>, baud: u32, cat_protocol: String, manual: crate::cat::RigState },
    /// Hermes Lite 2 over Ethernet (openHPSDR protocol 1); delivers cf32.
    Hl2(crate::hl2::Hl2Config),
    File { path: PathBuf, realtime: bool, looping: bool },
    Stdin,
}

pub struct OpenSource {
    pub reader: Box<dyn Read + Send>,
    pub child: Option<Child>,
}

impl SourceKind {
    /// Live hardware source (tuned by us, must never be blocked).
    pub fn is_hardware(&self) -> bool {
        matches!(self, SourceKind::Hackrf { .. } | SourceKind::Rsp1 { .. } | SourceKind::RtlSdr { .. } | SourceKind::Audio { .. } | SourceKind::Hl2(_))
    }
}

/// True if the external capture program `name` can be started.
pub fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("-h")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

/// Open the source. `tune_hz` is used for hardware sources.
pub fn open(kind: &SourceKind, rate: f64, tune_hz: f64) -> Result<OpenSource> {
    match kind {
        SourceKind::Hackrf { lna, vga, amp } => {
            let lna = (lna / 8) * 8;
            let vga = (vga / 2) * 2;
            let mut child = Command::new("hackrf_transfer")
                .args([
                    "-r",
                    "-",
                    "-f",
                    &format!("{}", tune_hz.round() as u64),
                    "-s",
                    &format!("{}", rate.round() as u64),
                    "-l",
                    &lna.min(40).to_string(),
                    "-g",
                    &vga.min(62).to_string(),
                    "-a",
                    if *amp { "1" } else { "0" },
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .context(t(M::ErrHackrfSpawn))?;
            let stdout = child.stdout.take().unwrap();
            Ok(OpenSource { reader: Box::new(stdout), child: Some(child) })
        }
        SourceKind::Rsp1 { gain } => {
            let mut child = Command::new("miri_sdr")
                .args([
                    "-f",
                    &format!("{}", tune_hz.round() as u64),
                    "-s",
                    &format!("{}", rate.round() as u64),
                    "-T",
                    "1", // SDRplay hardware flavour (RSP1 front end)
                    "-m",
                    "336", // 14-bit samples delivered as signed 16-bit I/Q
                    "-w",
                    "1536000",
                    "-g",
                    // miri_sdr multiplies -g by 10 ("tenths of a dB") and the library
                    // clamps to 0..=102 dB; 0 would mean "auto", which libmirisdr does
                    // not implement, so never pass it.
                    &format!("{:.1}", gain.clamp(1.0, 102.0) / 10.0),
                    "-",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .context(t(M::ErrMiriSpawn))?;
            let stdout = child.stdout.take().unwrap();
            Ok(OpenSource { reader: Box::new(stdout), child: Some(child) })
        }
        SourceKind::RtlSdr { gain, direct, upconverter_hz } => {
            let mut args = vec![
                "-f".to_string(),
                format!("{}", (tune_hz + upconverter_hz).round() as u64),
                "-s".to_string(),
                format!("{}", rate.round() as u64),
                "-g".to_string(),
                format!("{:.1}", gain.max(0.0)),
            ];
            if *direct > 0 {
                // rtl_sdr takes the input as an attached optional argument ("-D2").
                args.push(format!("-D{direct}"));
            }
            args.push("-".to_string());
            let mut child = Command::new("rtl_sdr")
                .args(&args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .context(t(M::ErrRtlSpawn))?;
            let stdout = child.stdout.take().unwrap();
            Ok(OpenSource { reader: Box::new(stdout), child: Some(child) })
        }
        SourceKind::Audio { device, .. } => {
            let dev = crate::cat::resolve_audio_device(device);
            let mut child = Command::new("arecord")
                .env("LC_ALL", "C") // English messages, recognised as errors by the engine
                .args(["-q", "-D", &dev, "-f", "S16_LE", "-r", "48000", "-c", "1", "-t", "raw", "-"])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .context(t(M::ErrArecordSpawn))?;
            let stdout = child.stdout.take().unwrap();
            Ok(OpenSource { reader: Box::new(stdout), child: Some(child) })
        }
        SourceKind::Hl2(cfg) => {
            let (reader, dev) = crate::hl2::open(cfg, rate, tune_hz)?;
            eprintln!("HL2: {}", dev.describe());
            Ok(OpenSource { reader: Box::new(reader), child: None })
        }
        SourceKind::File { path, .. } => open_file(path),
        SourceKind::Stdin => Ok(OpenSource { reader: Box::new(std::io::stdin()), child: None }),
    }
}

/// Open a recording; a `.zst` file (compressed with zstd) is read through
/// `zstd -dc`, so archived recordings play back without unpacking them.
pub fn open_file(path: &std::path::Path) -> Result<OpenSource> {
    if path.extension().is_some_and(|e| e == "zst") {
        let mut child = Command::new("zstd")
            .args(["-dc", "--"])
            .arg(path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("zstd -dc {} (is zstd installed?)", path.display()))?;
        let stdout = child.stdout.take().unwrap();
        return Ok(OpenSource { reader: Box::new(std::io::BufReader::with_capacity(1 << 20, stdout)), child: Some(child) });
    }
    let f = std::fs::File::open(path).with_context(|| tf(M::ErrOpenFile, &[&path.display()]))?;
    Ok(OpenSource { reader: Box::new(std::io::BufReader::with_capacity(1 << 20, f)), child: None })
}
