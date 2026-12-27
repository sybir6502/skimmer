//! Processing pipeline: source thread -> DSP thread -> shared state.

use crate::analyzer::{Analyzer, ChannelView};
use crate::dsp::Ddc;
use crate::i18n::{t, tf, M};
use crate::source::{self, SampleFormat, SourceKind};
use crate::spots::Spot;
use anyhow::Result;
use crossbeam_channel::{bounded, Sender};
use num_complex::Complex32;
use std::collections::VecDeque;
use std::io::Read;
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub source: SourceKind,
    pub format: SampleFormat,
    /// Input sample rate (Hz).
    pub rate: f64,
    /// Centre of the decoded band (Hz).
    pub band_center_hz: f64,
    /// Width of the decoded band (Hz, approximate).
    pub span_hz: f64,
    /// RF frequency of 0 Hz in a file/stdin recording.
    pub input_center_hz: f64,
    /// HackRF is tuned this far above the band centre to keep the DC spike out.
    pub lo_offset_hz: f64,
    /// Neural decoder model (text from the network instead of the classic decoder).
    pub neural: Option<Arc<crate::neural::Model>>,
    /// Another computer that helps with the neural decoder (`nnremote`).
    pub nn_remote: Option<String>,
    /// Write the input samples (cs16) to this file, with a `.meta` file beside it.
    pub record: Option<std::path::PathBuf>,
    /// With `record`: a directory that gets a new file every this many seconds.
    pub record_split: Option<f64>,
    /// Unix time of the first sample of a recording (spot times follow the input).
    pub start_unix: Option<f64>,
}

pub const WATERFALL_COLS: usize = 1200;
/// Noise window for transceiver audio: about ±400 Hz, so the slope of the
/// receiver's audio response is not mistaken for signals.
pub const AUDIO_NOISE_HALF_WIN: usize = 8;

#[derive(Default)]
pub struct Shared {
    pub status: String,
    pub running: bool,
    pub finished: bool,
    pub waterfall: VecDeque<Vec<u8>>,
    pub wf_generation: u64,
    pub freq_range: (f64, f64),
    pub channels: Vec<ChannelView>,
    pub spots: VecDeque<Spot>,
    pub dsp_load: f32,
    pub input_msps: f32,
    /// Transceiver state shown in the status line (audio source).
    pub rig: String,
    /// The band as it is decoded: sample rate and centre [Hz], and who else
    /// gets the samples (`listen`).
    pub baseband: (f64, f64),
    pub taps: Vec<Sender<Arc<Vec<Complex32>>>>,
}

/// Hand the samples to those who listen; forget the ones that have gone.
pub fn feed_taps(sh: &mut Shared, bb: &[Complex32]) {
    if !sh.taps.is_empty() {
        let b = Arc::new(bb.to_vec());
        // One that is slow misses samples, it does not hold up the decoder.
        sh.taps.retain(|t| !matches!(t.try_send(b.clone()), Err(crossbeam_channel::TrySendError::Disconnected(_))));
    }
}

pub struct Engine {
    stop: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
    threads: Vec<JoinHandle<()>>,
}

impl Engine {
    pub fn start(cfg: EngineConfig, shared: Arc<Mutex<Shared>>, spot_tx: Option<Sender<Spot>>) -> Result<Engine> {
        Self::start_with(cfg, shared, spot_tx, None)
    }

    /// As `start`, reading `reader` (already open, delivering `cfg.format`
    /// at `cfg.rate`, tuned to `cfg.band_center_hz`) instead of opening
    /// `cfg.source`: one receiver of several on a Hermes Lite 2.
    pub fn start_with(
        cfg: EngineConfig,
        shared: Arc<Mutex<Shared>>,
        spot_tx: Option<Sender<Spot>>,
        reader: Option<Box<dyn Read + Send>>,
    ) -> Result<Engine> {
        let mut cfg = cfg;
        // Audio from a transceiver: fixed rate and width, frequency from CAT.
        let mut cat = None;
        let mut rig_state = None;
        if let SourceKind::Audio { cat: port, baud, cat_protocol, manual, .. } = &cfg.source {
            let mut st = *manual;
            if let Some((mut c, desc)) =
                crate::cat::connect(port.as_deref().unwrap_or("none"), *baud, cat_protocol)
            {
                if let Some(s) = c.poll() {
                    st = s;
                }
                eprintln!("CAT: {desc}: {}", st.describe());
                cat = Some(c);
            }
            cfg.rate = crate::cat::AUDIO_RATE;
            cfg.span_hz = crate::cat::AUDIO_SPAN;
            (cfg.input_center_hz, cfg.band_center_hz) = st.plan();
            rig_state = Some(st);
        }
        let decim = (cfg.rate / cfg.span_hz).round().max(1.0) as usize;
        let (tune_hz, input_center) = match cfg.source {
            SourceKind::Hackrf { .. } | SourceKind::Rsp1 { .. } | SourceKind::RtlSdr { .. } => {
                let t = cfg.band_center_hz + cfg.lo_offset_hz;
                (t, t)
            }
            // Digital down-converter in the radio: no DC spike, tune to the centre.
            SourceKind::Hl2(_) => (cfg.band_center_hz, cfg.band_center_hz),
            _ => (cfg.input_center_hz, cfg.input_center_hz),
        };
        let shift = cfg.band_center_hz - input_center;
        if shift.abs() + cfg.span_hz / 2.0 > cfg.rate / 2.0 {
            anyhow::bail!(tf(
                M::ErrOutOfRange,
                &[
                    &format!("{:.1}", cfg.band_center_hz / 1e3),
                    &format!("{:.1}", input_center / 1e3),
                    &format!("{:.0}", cfg.rate / 2e3),
                ]
            ));
        }
        let src = match reader {
            Some(reader) => source::OpenSource { reader, child: None },
            None => source::open(&cfg.source, cfg.rate, tune_hz)?,
        };
        let stop = Arc::new(AtomicBool::new(false));
        let child = Arc::new(Mutex::new(None));
        let mut threads = Vec::new();

        let mut ddc = Ddc::new(cfg.rate, shift, decim);
        let mut analyzer = Analyzer::new(ddc.out_rate, cfg.band_center_hz);
        if let Some(m) = &cfg.neural {
            analyzer.set_neural(m.clone());
        }
        if cfg.format == SampleFormat::S16mono {
            analyzer.set_noise_half_win(AUDIO_NOISE_HALF_WIN);
        }
        analyzer.start_unix = cfg.start_unix;
        let mut recorder = match &cfg.record {
            // The band as the analyzer gets it (after the DDC): a third of
            // the raw HL2 stream at 192 kHz, and played back it decodes the same.
            Some(p) => {
                let r = match cfg.record_split {
                    Some(secs) => crate::record::Recorder::create_split(p, secs, ddc.out_rate, cfg.band_center_hz, cfg.start_unix),
                    None => crate::record::Recorder::create(p, ddc.out_rate, cfg.band_center_hz, cfg.start_unix),
                };
                // A missing recording disk must not stop the decoding.
                match r {
                    Ok(r) => Some(r),
                    Err(e) => {
                        let msg = format!("{}: {e:#}", crate::i18n::t(M::RecordError));
                        eprintln!("{msg}");
                        shared.lock().unwrap().status = msg;
                        None
                    }
                }
            }
            None => None,
        };
        {
            let mut sh = shared.lock().unwrap();
            sh.status = tf(
                M::StatusDecoding,
                &[
                    &format!("{:.1}", analyzer.freq_range().0 / 1e3),
                    &format!("{:.1}", analyzer.freq_range().1 / 1e3),
                ],
            );
            sh.running = true;
            sh.finished = false;
            sh.waterfall.clear();
            sh.channels.clear();
            sh.freq_range = analyzer.freq_range();
            sh.baseband = (ddc.out_rate, cfg.band_center_hz);
            sh.taps.clear();
            sh.rig = rig_state.map(|s| s.describe()).unwrap_or_default();
        }

        // CAT polling thread: publishes the latest transceiver state.
        let rig_now: Arc<Mutex<Option<crate::cat::RigState>>> = Arc::new(Mutex::new(rig_state));
        if let Some(mut c) = cat {
            let stop = stop.clone();
            let rig_now = rig_now.clone();
            threads.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    if let Some(s) = c.poll() {
                        *rig_now.lock().unwrap() = Some(s);
                    }
                    std::thread::sleep(Duration::from_millis(400));
                }
            }));
        }

        let mut src = src;
        if let Some(mut c) = src.child.take() {
            if let Some(mut err) = c.stderr.take() {
                let shared2 = shared.clone();
                let tag = match cfg.source {
                    SourceKind::Rsp1 { .. } => "RSP1",
                    SourceKind::RtlSdr { .. } => "RTL-SDR",
                    SourceKind::Audio { .. } => "Audio",
                    _ => "HackRF",
                };
                threads.push(std::thread::spawn(move || {
                    let mut buf = [0u8; 4096];
                    let mut line = String::new();
                    while let Ok(n) = err.read(&mut buf) {
                        if n == 0 {
                            break;
                        }
                        line.push_str(&String::from_utf8_lossy(&buf[..n]));
                        while let Some(p) = line.find('\n') {
                            let l: String = line.drain(..=p).collect();
                            let l = l.trim();
                            if !l.is_empty() && !l.contains("MiB / ") {
                                eprintln!("{tag}: {l}");
                                let low = l.to_lowercase();
                                if low.contains("error") || low.contains("failed") || low.contains("no supported") {
                                    shared2.lock().unwrap().status = format!("{tag}: {l}");
                                }
                            }
                        }
                    }
                }));
            }
            *child.lock().unwrap() = Some(c);
        }

        let (tx, rx) = bounded::<Vec<Complex32>>(64);
        if cfg.source.is_hardware() || matches!(cfg.source, SourceKind::File { realtime: true, .. }) {
            crate::neural::LIVE.store(true, Ordering::Relaxed);
        }
        if let (Some(m), Some(addr)) = (&cfg.neural, &cfg.nn_remote) {
            // One connection serves all bands.
            static STARTED: std::sync::Once = std::sync::Once::new();
            STARTED.call_once(|| crate::nnremote::start(addr.clone(), m.clone()));
        }
        // Source thread
        {
            let stop = stop.clone();
            let kind = cfg.source.clone();
            let fmt = cfg.format;
            let rate = cfg.rate;
            let shared = shared.clone();
            let mut reader = src.reader;
            let child_slot = child.clone();
            threads.push(std::thread::spawn(move || {
                let realtime = matches!(kind, SourceKind::File { realtime: true, .. });
                let looping = matches!(kind, SourceKind::File { looping: true, .. });
                let mut bytes = vec![0u8; 1 << 18];
                let mut have = 0usize;
                let t0 = Instant::now();
                let mut sent: u64 = 0;
                let mut dropped = 0u64;
                loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let n = match reader.read(&mut bytes[have..]) {
                        Ok(0) | Err(_) => {
                            if looping
                                && let SourceKind::File { path, .. } = &kind
                                    && let Ok(src) = crate::source::open_file(path) {
                                        reader = src.reader;
                                        if let Some(mut old) = std::mem::replace(&mut *child_slot.lock().unwrap(), src.child) {
                                            let _ = old.wait();
                                        }
                                        continue;
                                    }
                            break;
                        }
                        Ok(n) => n,
                    };
                    have += n;
                    let mut out = Vec::new();
                    let used = fmt.convert(&bytes[..have], &mut out);
                    bytes.copy_within(used..have, 0);
                    have -= used;
                    sent += out.len() as u64;
                    if realtime {
                        let due = Duration::from_secs_f64(sent as f64 / rate);
                        let el = t0.elapsed();
                        if due > el {
                            std::thread::sleep(due - el);
                        }
                    }
                    let live = kind.is_hardware();
                    if live {
                        // Never block the hardware reader: drop if DSP is behind.
                        if tx.try_send(out).is_err() {
                            dropped += 1;
                            if dropped % 16 == 1 {
                                shared.lock().unwrap().status =
                                    t(M::StatusOverrun).into();
                            }
                        }
                    } else if tx.send(out).is_err() {
                        break;
                    }
                }
            }));
        }

        // DSP thread
        {
            let shared = shared.clone();
            let stop = stop.clone();
            let neural = cfg.neural.clone();
            let rate = cfg.rate;
            let span = cfg.span_hz;
            let mut cur_rig = rig_state;
            // Diagnostics: SKIMMER_CHANNEL_LOG=path writes every closed channel
            // (end time, kHz, WPM, SNR, full text) for offline evaluation.
            let mut chan_log = std::env::var_os("SKIMMER_CHANNEL_LOG")
                .and_then(|p| std::fs::File::create(p).ok())
                .map(std::io::BufWriter::new);
            if chan_log.is_some() {
                analyzer.keep_retired = true;
            }
            fn log_views(w: &mut Option<std::io::BufWriter<std::fs::File>>, t: f64, v: &[crate::analyzer::ChannelView]) {
                use std::io::Write;
                if let Some(w) = w {
                    for c in v {
                        let _ = writeln!(w, "{t:.1}\t{:.2}\t{:.0}\t{:.0}\t{}", c.freq_hz / 1e3, c.wpm, c.snr_db, c.text.trim());
                    }
                }
            }
            threads.push(std::thread::spawn(move || {
                let mut bb = Vec::new();
                let mut last_view = Instant::now();
                let mut busy = Duration::ZERO;
                let mut samples = 0u64;
                let mut win_start = Instant::now();
                while let Ok(chunk) = rx.recv() {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    // The transceiver was retuned: restart the analysis on the new band.
                    let latest = *rig_now.lock().unwrap();
                    if let (Some(new), Some(old)) = (latest, cur_rig)
                        && new != old
                    {
                        cur_rig = Some(new);
                        let (ic, bc) = new.plan();
                        let decim = (rate / span).round().max(1.0) as usize;
                        ddc = Ddc::new(rate, bc - ic, decim);
                        analyzer = Analyzer::new(ddc.out_rate, bc);
                        analyzer.set_noise_half_win(AUDIO_NOISE_HALF_WIN);
                        if let Some(m) = &neural {
                            analyzer.set_neural(m.clone());
                        }
                        let mut sh = shared.lock().unwrap();
                        sh.rig = new.describe();
                        sh.freq_range = analyzer.freq_range();
                        sh.baseband = (ddc.out_rate, bc);
                        sh.taps.clear();
                        sh.channels.clear();
                        sh.waterfall.clear();
                        sh.status = tf(
                            M::StatusDecoding,
                            &[
                                &format!("{:.1}", analyzer.freq_range().0 / 1e3),
                                &format!("{:.1}", analyzer.freq_range().1 / 1e3),
                            ],
                        );
                    }
                    let t = Instant::now();
                    bb.clear();
                    ddc.process(&chunk, &mut bb);
                    if let Some(r) = recorder.as_mut()
                        && let Err(e) = r.write(&bb)
                    {
                        shared.lock().unwrap().status = format!("{}: {e}", crate::i18n::t(M::RecordError));
                        recorder = None;
                    }
                    feed_taps(&mut shared.lock().unwrap(), &bb);
                    analyzer.process(&bb);
                    busy += t.elapsed();
                    samples += chunk.len() as u64;

                    if !analyzer.retired.is_empty() {
                        let r = std::mem::take(&mut analyzer.retired);
                        log_views(&mut chan_log, analyzer.time_now(), &r);
                    }
                    let wf = std::mem::take(&mut analyzer.wf_out);
                    let spots = std::mem::take(&mut analyzer.spots_out);
                    let views = if last_view.elapsed() > Duration::from_millis(150) {
                        last_view = Instant::now();
                        Some(analyzer.views())
                    } else {
                        None
                    };
                    let mut sh = shared.lock().unwrap();
                    for col in wf {
                        sh.waterfall.push_back(col);
                        sh.wf_generation += 1;
                        if sh.waterfall.len() > WATERFALL_COLS {
                            sh.waterfall.pop_front();
                        }
                    }
                    for s in spots {
                        if let Some(tx) = &spot_tx {
                            let _ = tx.send(s.clone());
                        }
                        sh.spots.push_front(s);
                        if sh.spots.len() > 1000 {
                            sh.spots.pop_back();
                        }
                    }
                    if let Some(v) = views {
                        sh.channels = v;
                    }
                    let el = win_start.elapsed().as_secs_f32();
                    if el > 1.0 {
                        sh.dsp_load = busy.as_secs_f32() / el;
                        sh.input_msps = samples as f32 / el / 1e6;
                        busy = Duration::ZERO;
                        samples = 0;
                        win_start = Instant::now();
                    }
                }
                analyzer.finish();
                let r = std::mem::take(&mut analyzer.retired);
                log_views(&mut chan_log, analyzer.time_now(), &r);
                log_views(&mut chan_log, analyzer.time_now(), &analyzer.views());
                let spots = std::mem::take(&mut analyzer.spots_out);
                let mut sh = shared.lock().unwrap();
                for s in spots {
                    if let Some(tx) = &spot_tx {
                        let _ = tx.send(s.clone());
                    }
                    sh.spots.push_front(s);
                }
                sh.channels = analyzer.views();
                sh.running = false;
                sh.finished = true;
                if !stop.load(Ordering::Relaxed) {
                    sh.status = t(M::StatusEnd).into();
                }
            }));
        }

        Ok(Engine { stop, child, threads })
    }

    pub fn stop(self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(mut c) = self.child.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        for t in self.threads {
            let _ = t.join();
        }
    }

    /// Wait until the input ends (file/stdin).
    pub fn wait(self) {
        for t in self.threads {
            let _ = t.join();
        }
    }
}
