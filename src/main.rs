mod analyzer;
mod bayes;
mod bench;
mod dataset;
mod dataset_real;
mod cluster;
mod cat;
mod config;
mod i18n;
mod decoder;
mod listen;
mod neural;
mod nnremote;
mod dsp;
mod engine;
mod upload;
mod web;
mod words;
mod hl2;
mod transmit;
mod siggen;
mod gui;
mod morse;
mod record;
mod source;
mod spots;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use clap::{CommandFactory, FromArgMatches};
use engine::{Engine, EngineConfig, Shared};
use i18n::{t, tf, Lang, M};
use std::ffi::OsString;
use source::{SampleFormat, SourceKind};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Parser)]
#[command(
    name = "skimmer",
    version,
    about = "Multi-channel CW decoder (skimmer) for SDR receivers",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
    #[command(flatten)]
    run: RunArgs,
    /// Interface language: en, pl, it, de, es, uk, hr
    #[arg(long, global = true, value_enum, ignore_case = true)]
    #[allow(dead_code)] // consumed in prepare_args, kept here for --help
    lang: Option<Lang>,
    /// Configuration file (default ~/.config/skimmer/skimmer.conf)
    #[arg(long, global = true, value_name = "PATH")]
    #[allow(dead_code)] // consumed in prepare_args, kept here for --help
    config: Option<PathBuf>,
    /// Do not read the configuration file
    #[arg(long, global = true)]
    #[allow(dead_code)] // consumed in prepare_args, kept here for --help
    no_config: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Graphical window with waterfall and list of decoded stations (default)
    Gui(RunArgs),
    /// Decode in the terminal: prints spots, channel texts at the end
    Decode(RunArgs),
    /// Generate a test IQ signal with several CW stations
    Gen(GenArgs),
    /// Measure decoding quality on random test stations
    Bench(BenchArgs),
    /// Write training data for a neural decoder
    Dataset(DatasetArgs),
    /// Training data from a real recording, labelled by the Bayesian decoder
    DatasetReal(DatasetRealArgs),
    /// Run the neural decoder for a skimmer on another computer (its --nn-remote)
    NnServer(NnServerArgs),
    /// Write every word read in a recording, with time and frequency, as JSON lines
    Words(WordsArgs),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum DecoderArg {
    Classic,
    Bayes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum SourceArg {
    Hackrf,
    Rsp1,
    Rtlsdr,
    Hl2,
    Audio,
    File,
    Stdin,
}

#[derive(Args, Clone, Debug)]
pub struct RunArgs {
    /// IQ sample source
    #[arg(long, value_enum, default_value_t = SourceArg::Hackrf)]
    pub source: SourceArg,
    /// IQ file (for --source file)
    #[arg(long)]
    pub file: Option<PathBuf>,
    /// Sample format of file/stdin
    #[arg(long, value_enum, default_value_t = SampleFormat::S8)]
    pub format: SampleFormat,
    /// Input sample rate [Hz]
    #[arg(long, default_value_t = 2_000_000.0)]
    pub rate: f64,
    /// Centre of the decoded band [kHz]
    #[arg(long, default_value_t = 7020.0)]
    pub freq: f64,
    /// Hermes Lite 2: band centres [kHz], one receiver each (up to 4)
    #[arg(long, value_delimiter = ',')]
    pub bands: Vec<f64>,
    /// Width of the decoded band [kHz]
    #[arg(long, default_value_t = 50.0)]
    pub span: f64,
    /// Centre frequency of the file/stdin recording [kHz] (default = --freq)
    #[arg(long)]
    pub input_center: Option<f64>,
    /// HackRF: LNA gain (0-40, step 8)
    #[arg(long, default_value_t = 24)]
    pub lna: u32,
    /// HackRF: VGA gain (0-62, step 2)
    #[arg(long, default_value_t = 30)]
    pub vga: u32,
    /// HackRF: enable RF preamplifier (+14 dB)
    #[arg(long)]
    pub amp: bool,
    /// RSP1: gain in dB (1-102)
    #[arg(long, default_value_t = 60.0)]
    pub rsp_gain: f32,
    /// RTL-SDR: gain in dB (0 = automatic)
    #[arg(long, default_value_t = 40.0)]
    pub rtl_gain: f32,
    /// RTL-SDR: direct sampling for HF (0 = off, 1 = I input, 2 = Q input, e.g. RTL-SDR Blog V3)
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=2))]
    pub rtl_direct: u8,
    /// RTL-SDR: upconverter frequency [kHz], e.g. 125000 for Ham It Up (0 = none)
    #[arg(long, default_value_t = 0.0)]
    pub upconverter: f64,
    /// Hermes Lite 2: IP address of the radio (auto = find it on the local network)
    #[arg(long, default_value = "auto")]
    pub hl2_addr: String,
    /// Hermes Lite 2: LNA gain in dB (-12 to 48)
    #[arg(long, default_value_t = 20, allow_hyphen_values = true, value_parser = clap::value_parser!(i32).range(-12..=48))]
    pub hl2_gain: i32,
    /// Hermes Lite 2: do not switch the N2ADR filter board by band
    #[arg(long)]
    pub hl2_no_filters: bool,
    /// Hermes Lite 2: let programs on this computer send CW through this TCP port, with skimmer decode --bands (0 = off). Without --tx-drive only a rehearsal, nothing is transmitted
    #[arg(long, default_value_t = 0)]
    pub tx_port: u16,
    /// Hermes Lite 2: transmitter drive, 1 to 15 (0 = never transmit). Check the antenna first
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=15))]
    pub tx_drive: u8,
    /// Audio: capture device (ALSA name, e.g. plughw:CARD=Device,DEV=0; auto = first USB sound card)
    #[arg(long, default_value = "auto")]
    pub audio_device: String,
    /// Audio: transceiver mode when CAT is not used
    #[arg(long, value_enum, default_value_t = cat::Sideband::Usb)]
    pub audio_mode: cat::Sideband,
    /// Audio: CW pitch [Hz] when CAT is not used
    #[arg(long, default_value_t = 600.0)]
    pub cw_pitch: f64,
    /// Audio: CAT serial port for the dial frequency and mode (auto, none or e.g. /dev/ttyUSB0)
    #[arg(long, default_value = "auto")]
    pub cat: String,
    /// Audio: CAT baud rate tried first (others are tried automatically)
    #[arg(long, default_value_t = 38400)]
    pub cat_baud: u32,
    /// Audio: CAT protocol (auto, yaesu, icom, or an Icom CI-V address in hex, e.g. 94 for the IC-7300)
    #[arg(long, default_value = "auto")]
    pub cat_protocol: String,
    /// HackRF: tuning offset from band centre [kHz] (avoids the DC spike)
    #[arg(long, default_value_t = 250.0)]
    pub lo_offset: f64,
    /// File: play back in real time
    #[arg(long)]
    pub realtime: bool,
    /// File: play back in a loop
    #[arg(long = "loop")]
    pub looping: bool,
    /// Telnet server (DX cluster) port for spots, 0 = disabled
    #[arg(long, default_value_t = 7300)]
    pub telnet_port: u16,
    /// Web dashboard port (spots, channels, waterfall in a browser; 0 = off)
    #[arg(long, default_value_t = 0)]
    pub http_port: u16,
    /// Every word read, with time and frequency, as JSON lines on this TCP port (for other programs; 0 = off)
    #[arg(long, default_value_t = 0)]
    pub words_port: u16,
    /// Narrow receivers for listening to single stations over the network, on this TCP port (for other programs; 0 = off)
    #[arg(long, default_value_t = 0)]
    pub audio_port: u16,
    /// Send spots to this web service as JSON (HTTP POST; 50 MHz and up, live reception only)
    #[arg(long, value_name = "URL", default_value = "")]
    pub spot_url: String,
    /// HTTP header with the key for --spot-url, "Name: value" (better kept in the configuration file)
    #[arg(long, value_name = "HEADER", default_value = "")]
    pub spot_auth: String,
    /// Callsign used as the "spotter" in the telnet server
    #[arg(long, default_value = "SKIMMER")]
    pub mycall: String,
    /// Operator name shown in the telnet greeting (default: the callsign)
    #[arg(long, default_value = "")]
    pub op_name: String,
    /// Station location (QTH) shown in the telnet greeting
    #[arg(long, default_value = "")]
    pub qth: String,
    /// 6-character Maidenhead locator shown in the telnet greeting (needed by the RBN Aggregator)
    #[arg(long, default_value = "")]
    pub grid: String,
    /// Telnet greeting in the format the RBN Aggregator recognises (starts with "CW Skimmer")
    #[arg(long)]
    pub rbn_compat: bool,
    /// Neural decoder model (.cwnn file from train/train_cw.py); without it the classic decoder is used
    #[arg(long, value_name = "PATH")]
    pub model: Option<PathBuf>,
    /// Let `skimmer nn-server` at this address (host:port, best the end of an SSH tunnel) help with the neural decoder; needs the same --model
    #[arg(long, value_name = "HOST:PORT", requires = "model")]
    pub nn_remote: Option<String>,
    /// Record the input samples to this file (cs16, with PATH.meta beside it) for playback with --source file
    #[arg(long, value_name = "PATH")]
    pub record: Option<PathBuf>,
    /// Record into the directory given by --record, a new file every this many seconds (3600: hourly files on the hour)
    #[arg(long, value_name = "SECONDS")]
    pub record_split: Option<f64>,
    /// Callsign database (MASTER.SCP); default ~/.config/skimmer/MASTER.SCP if present, "none" = off
    #[arg(long, value_name = "PATH")]
    pub scp: Option<PathBuf>,
    /// Back end of the classic decoder: classic (thresholds) or bayes (hypothesis search, fewer false calls)
    #[arg(long, value_enum, default_value_t = DecoderArg::Classic)]
    pub decoder: DecoderArg,
}

impl RunArgs {
    /// Load the callsign database, if there is one.
    pub fn load_scp(&self) {
        analyzer::set_bayes(self.decoder == DecoderArg::Bayes);
        let path = match &self.scp {
            Some(p) if p.as_os_str() == "none" => return,
            Some(p) => Some(p.clone()),
            None => config::default_path()
                .and_then(|c| c.parent().map(|d| d.join("MASTER.SCP")))
                .filter(|p| p.exists()),
        };
        if let Some(p) = path {
            match spots::load_scp(&p) {
                Ok(n) => eprintln!("{}", tf(M::ScpLoaded, &[&n, &p.display()])),
                Err(e) => eprintln!("{}: {e}", p.display()),
            }
        }
    }
}

impl RunArgs {
    /// Samples come from a receiver, not from a recording or a pipe.
    pub fn live(&self) -> bool {
        !matches!(self.source, SourceArg::File | SourceArg::Stdin)
    }

    /// Start sending spots to `--spot-url`, if it is set.
    pub fn uploader(&self) -> Option<upload::Uploader> {
        if self.spot_url.is_empty() {
            return None;
        }
        match upload::Uploader::start(&self.spot_url, &self.spot_auth, &self.mycall, &self.grid) {
            Ok(u) => {
                eprintln!("Spot upload: {}", self.spot_url);
                u.set_enabled(self.live());
                Some(u)
            }
            Err(e) => {
                eprintln!("Spot upload: {e}");
                None
            }
        }
    }

    pub fn station(&self) -> cluster::Station {
        cluster::Station {
            call: self.mycall.clone(),
            name: self.op_name.clone(),
            qth: self.qth.clone(),
            grid: self.grid.clone(),
            rbn_compat: self.rbn_compat,
        }
    }
}

impl Default for RunArgs {
    fn default() -> Self {
        Cli::parse_from(["skimmer"]).run
    }
}

impl RunArgs {
    pub fn engine_config(&self) -> Result<EngineConfig> {
        let source = match self.source {
            SourceArg::Hackrf => SourceKind::Hackrf { lna: self.lna, vga: self.vga, amp: self.amp },
            SourceArg::Rsp1 => SourceKind::Rsp1 { gain: self.rsp_gain },
            SourceArg::Rtlsdr => SourceKind::RtlSdr {
                gain: self.rtl_gain,
                direct: self.rtl_direct,
                upconverter_hz: self.upconverter * 1e3,
            },
            SourceArg::Hl2 => SourceKind::Hl2(hl2::Hl2Config {
                addr: self.hl2_addr.clone(),
                gain: self.hl2_gain,
                n2adr: !self.hl2_no_filters,
            }),
            SourceArg::Audio => SourceKind::Audio {
                device: self.audio_device.clone(),
                cat: Some(self.cat.clone()),
                baud: self.cat_baud,
                cat_protocol: self.cat_protocol.clone(),
                manual: cat::RigState {
                    dial_hz: self.freq * 1e3,
                    mode: self.audio_mode,
                    pitch_hz: self.cw_pitch,
                },
            },
            SourceArg::File => SourceKind::File {
                path: self
                    .file
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!(t(M::ErrFileNeedsPath)))?,
                realtime: self.realtime,
                looping: self.looping,
            },
            SourceArg::Stdin => SourceKind::Stdin,
        };
        // A recording made with --record carries its own format, rate,
        // centre and start time.
        let meta = match (&source, self.source) {
            (SourceKind::File { path, .. }, SourceArg::File) => record::read_meta(path)?,
            _ => None,
        };
        if let Some(m) = &meta {
            eprintln!("{}", tf(M::RecordMeta, &[&format!("{:.1}", m.center_hz / 1e3), &m.rate]));
        }
        Ok(EngineConfig {
            source,
            format: match self.source {
                SourceArg::Hackrf => SampleFormat::S8,
                SourceArg::Rsp1 => SampleFormat::Cs16,
                SourceArg::Rtlsdr => SampleFormat::U8,
                SourceArg::Hl2 => SampleFormat::Cf32,
                SourceArg::Audio => SampleFormat::S16mono,
                _ => meta.as_ref().map(|m| m.format).unwrap_or(self.format),
            },
            rate: match self.source {
                SourceArg::Hl2 => hl2::pick_rate(self.rate, self.span * 1e3),
                _ => meta.as_ref().map(|m| m.rate).unwrap_or(self.rate),
            },
            band_center_hz: self.freq * 1e3,
            span_hz: self.span * 1e3,
            input_center_hz: match (self.input_center, &meta) {
                (Some(c), _) => c * 1e3,
                (None, Some(m)) => m.center_hz,
                (None, None) => self.freq * 1e3,
            },
            lo_offset_hz: self.lo_offset * 1e3,
            neural: load_model(self.model.as_deref())?,
            nn_remote: self.nn_remote.clone(),
            record: self.record.clone(),
            record_split: self.record_split,
            start_unix: meta.and_then(|m| m.start_unix),
        })
    }
}

#[derive(Args)]
struct NnServerArgs {
    /// Neural decoder model, the same file as the skimmer's --model
    #[arg(long)]
    model: PathBuf,
    /// Address to listen on; there is no authentication, so keep it local and use an SSH tunnel
    #[arg(long, default_value = "127.0.0.1:7390")]
    listen: String,
}

fn load_model(path: Option<&std::path::Path>) -> Result<Option<Arc<neural::Model>>> {
    path.map(|p| neural::Model::load(p).map(Arc::new)).transpose()
}

#[derive(Args)]
struct GenArgs {
    /// Output file ("-" = stdout)
    #[arg(short, long, default_value = "-")]
    out: String,
    /// Input sample rate [Hz]
    #[arg(long, default_value_t = 2_000_000.0)]
    rate: f64,
    /// Centre frequency of the recording [kHz]
    #[arg(long, default_value_t = 7200.0)]
    center: f64,
    /// Length [s]
    #[arg(long, default_value_t = 60.0)]
    seconds: f64,
    /// Noise RMS level (full scale = 1)
    #[arg(long, default_value_t = 0.08)]
    noise: f64,
    /// SNR offset applied to all stations [dB]
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    snr_offset: f64,
    /// Sample format
    #[arg(long, value_enum, default_value_t = SampleFormat::S8)]
    format: SampleFormat,
    /// Random seed
    #[arg(long, default_value_t = 12345)]
    seed: u64,
}

#[derive(Args, Clone, Debug)]
struct WordsArgs {
    /// Recording made with --record (with its .meta file)
    file: PathBuf,
    /// Width of the decoded band [kHz]
    #[arg(long, default_value_t = 64.0)]
    span: f64,
    /// Start this many seconds into the recording
    #[arg(long, default_value_t = 0.0)]
    skip: f64,
    /// Decode this many seconds (0 = to the end)
    #[arg(long, default_value_t = 0.0)]
    seconds: f64,
    /// Back end of the decoder
    #[arg(long, value_enum, default_value_t = DecoderArg::Bayes)]
    decoder: DecoderArg,
}

#[derive(Args, Clone, Debug)]
struct BenchArgs {
    /// Number of test runs
    #[arg(long, default_value_t = 20)]
    runs: u64,
    /// Length of one run [s]
    #[arg(long, default_value_t = 60.0)]
    seconds: f64,
    /// Stations per run
    #[arg(long, default_value_t = 12)]
    stations: usize,
    /// Lowest station SNR [dB in 50 Hz]
    #[arg(long, default_value_t = -3.0, allow_hyphen_values = true)]
    snr_min: f64,
    /// Highest station SNR [dB in 50 Hz]
    #[arg(long, default_value_t = 25.0, allow_hyphen_values = true)]
    snr_max: f64,
    /// Slowest keying speed [WPM]
    #[arg(long, default_value_t = 14.0)]
    wpm_min: f64,
    /// Fastest keying speed [WPM]
    #[arg(long, default_value_t = 40.0)]
    wpm_max: f64,
    /// Transceiver audio (3 kHz wide, up to 6 stations) instead of IQ
    #[arg(long)]
    audio: bool,
    /// Also write per-station results to this JSON file
    #[arg(long, value_name = "PATH")]
    json: Option<String>,
    /// Random seed
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Worker threads (0 = all processors)
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Neural decoder model (.cwnn file from train/train_cw.py); without it the classic decoder is used
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,
    /// Back end of the classic decoder: classic (thresholds) or bayes (hypothesis search, fewer false calls)
    #[arg(long, value_enum, default_value_t = DecoderArg::Classic)]
    decoder: DecoderArg,
}

#[derive(Args, Clone, Debug)]
struct DatasetArgs {
    /// Output directory
    #[arg(short, long)]
    out: PathBuf,
    /// Number of examples
    #[arg(long, default_value_t = 10000)]
    count: usize,
    /// Lowest SNR [dB in 50 Hz]
    #[arg(long, default_value_t = -6.0, allow_hyphen_values = true)]
    snr_min: f64,
    /// Highest SNR [dB in 50 Hz]
    #[arg(long, default_value_t = 20.0, allow_hyphen_values = true)]
    snr_max: f64,
    /// Slowest keying speed [WPM]
    #[arg(long, default_value_t = 12.0)]
    wpm_min: f64,
    /// Fastest keying speed [WPM]
    #[arg(long, default_value_t = 45.0)]
    wpm_max: f64,
    /// Random seed
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Worker threads (0 = all processors)
    #[arg(long, default_value_t = 0)]
    threads: usize,
}

#[derive(Args, Debug)]
struct DatasetRealArgs {
    /// Recording made with --record (cs16 with a .meta file beside it)
    #[arg(long)]
    file: PathBuf,
    /// Output directory
    #[arg(short, long)]
    out: PathBuf,
    /// Width of the decoded band [kHz]
    #[arg(long, default_value_t = 60.0)]
    span: f64,
    /// Keep a transmission only if every character was read with at least this confidence
    #[arg(long, default_value_t = 0.5)]
    min_conf: f32,
    /// Lowest SNR of a kept transmission [dB]
    #[arg(long, default_value_t = 6.0, allow_hyphen_values = true)]
    min_snr: f32,
    /// Callsign database (MASTER.SCP): every callsign of a label must be in it
    #[arg(long)]
    scp: PathBuf,
    /// RBN log recorded at the same time (tools/rbn_log.py): calls it confirmed correct misreads, and transmissions with them are kept at any confidence
    #[arg(long)]
    rbn: Option<PathBuf>,
}

fn threads(n: usize) -> usize {
    if n > 0 {
        n
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }
}

/// Pick the language before clap runs (so `--help` is translated) and remove
/// the language option from the arguments, so it may appear anywhere:
/// `--lang pl`, `--lang=pl` or `lang=PL`. `SKIMMER_LANG` is the fallback.
/// Long options of the decode/gui commands: (all names, names of value-less flags).
fn run_option_names() -> (Vec<String>, Vec<String>) {
    let cmd = Cli::command();
    let mut names = Vec::new();
    let mut flags = Vec::new();
    if let Some(sub) = cmd.find_subcommand("decode") {
        for a in sub.get_arguments() {
            if let Some(l) = a.get_long() {
                names.push(l.to_string());
                if !a.get_action().takes_values() {
                    flags.push(l.to_string());
                }
            }
        }
    }
    (names, flags)
}

/// Read the configuration file and return the arguments it stands for and
/// its language setting. `--config PATH` and `--no-config` are taken out of
/// `raw` here.
fn config_args(raw: &mut Vec<OsString>) -> (Vec<OsString>, Option<String>) {
    let mut path = config::default_path();
    let mut explicit = false;
    let mut use_cfg = true;
    let mut i = 1;
    while i < raw.len() {
        let a = raw[i].to_string_lossy().to_string();
        if a == "--no-config" {
            use_cfg = false;
            raw.remove(i);
        } else if a == "--config" {
            raw.remove(i);
            if i < raw.len() {
                path = Some(PathBuf::from(raw.remove(i)));
                explicit = true;
            }
        } else if let Some(p) = a.strip_prefix("--config=") {
            path = Some(PathBuf::from(p));
            explicit = true;
            raw.remove(i);
        } else {
            i += 1;
        }
    }
    // `gen`, `bench` and `dataset` take no settings from the file.
    let is_gen = raw.get(1).is_some_and(|a| {
        let a = a.to_string_lossy().to_lowercase();
        a == "gen" || a == "bench" || a == "dataset"
    });
    let Some(path) = path.filter(|_| use_cfg && !is_gen) else { return (Vec::new(), None) };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !explicit => return (Vec::new(), None),
        Err(e) => {
            eprintln!("{}", tf(M::ConfigError, &[&path.display(), &e]));
            std::process::exit(2);
        }
    };
    let pairs = match config::parse(&text) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{}", tf(M::ConfigError, &[&path.display(), &e]));
            std::process::exit(2);
        }
    };
    let (names, flags) = run_option_names();
    let mut lang = None;
    let mut known = Vec::new();
    for (k, v) in pairs {
        if k == "lang" {
            lang = Some(v);
        } else if names.contains(&k) && k != "help" {
            known.push((k, v));
        } else {
            eprintln!("{}", tf(M::ConfigUnknown, &[&path.display(), &k]));
        }
    }
    (config::to_args(&known, &flags).into_iter().map(OsString::from).collect(), lang)
}

fn prepare_args() -> Vec<OsString> {
    let mut raw: Vec<OsString> = std::env::args_os().collect();
    let (cfg, cfg_lang) = config_args(&mut raw);
    // Config values go right after the subcommand (or the program name), so
    // the command line, which follows, overrides them. `gen` and other
    // commands without the run options take none.
    let first = raw.get(1).map(|a| a.to_string_lossy().to_lowercase());
    match first.as_deref() {
        Some("gen" | "bench" | "dataset" | "dataset-real" | "words" | "nn-server") => {}
        Some("gui") | Some("decode") => {
            raw.splice(2..2, cfg);
        }
        _ => {
            raw.splice(1..1, cfg);
        }
    }

    let mut lang = cfg_lang.as_deref().and_then(Lang::parse);
    if let Some(l) = std::env::var("SKIMMER_LANG").ok().and_then(|v| Lang::parse(&v)) {
        lang = Some(l);
    }
    let mut out = Vec::new();
    let mut it = raw.into_iter();
    if let Some(prog) = it.next() {
        out.push(prog);
    }
    let mut value: Option<String> = None;
    while let Some(arg) = it.next() {
        let lower = arg.to_string_lossy().to_lowercase();
        if lower == "--lang" {
            value = Some(it.next().map(|v| v.to_string_lossy().to_string()).unwrap_or_default());
        } else if let Some(v) = lower.strip_prefix("--lang=").or_else(|| lower.strip_prefix("lang=")) {
            value = Some(v.to_string());
        } else {
            out.push(arg);
        }
    }
    if let Some(v) = value {
        match Lang::parse(&v) {
            Some(l) => lang = Some(l),
            None => {
                eprintln!("{} ('{v}')", t(M::ArgLang));
                std::process::exit(2);
            }
        }
    }
    if let Some(l) = lang {
        i18n::set(l);
    }
    out
}

fn localize_run_args(cmd: clap::Command) -> clap::Command {
    cmd.mut_args(|a| {
        let m = match a.get_id().as_str() {
            "source" => M::ArgSource,
            "file" => M::ArgFile,
            "format" => M::ArgFormat,
            "rate" => M::ArgRate,
            "freq" => M::ArgFreq,
            "bands" => M::ArgBands,
            "span" => M::ArgSpan,
            "input_center" => M::ArgInputCenter,
            "lna" => M::ArgLna,
            "vga" => M::ArgVga,
            "amp" => M::ArgAmp,
            "lo_offset" => M::ArgLoOffset,
            "rsp_gain" => M::ArgRspGain,
            "rtl_gain" => M::ArgRtlGain,
            "rtl_direct" => M::ArgRtlDirect,
            "upconverter" => M::ArgUpconverter,
            "hl2_addr" => M::ArgHl2Addr,
            "hl2_gain" => M::ArgHl2Gain,
            "hl2_no_filters" => M::ArgHl2NoFilters,
            "tx_port" => M::ArgTxPort,
            "tx_drive" => M::ArgTxDrive,
            "audio_device" => M::ArgAudioDevice,
            "audio_mode" => M::ArgAudioMode,
            "cw_pitch" => M::ArgCwPitch,
            "cat" => M::ArgCat,
            "cat_baud" => M::ArgCatBaud,
            "cat_protocol" => M::ArgCatProtocol,
            "realtime" => M::ArgRealtime,
            "looping" => M::ArgLoop,
            "telnet_port" => M::ArgTelnetPort,
            "http_port" => M::ArgHttpPort,
            "words_port" => M::ArgWordsPort,
            "audio_port" => M::ArgAudioPort,
            "spot_url" => M::ArgSpotUrl,
            "spot_auth" => M::ArgSpotAuth,
            "mycall" => M::ArgMycall,
            "op_name" => M::ArgOpName,
            "qth" => M::ArgQth,
            "grid" => M::ArgGrid,
            "rbn_compat" => M::ArgRbnCompat,
            "model" => M::ArgModel,
            "record" => M::ArgRecord,
            "scp" => M::ArgScp,
            "decoder" => M::ArgDecoder,
            "lang" => M::ArgLang,
            "config" => M::ArgConfig,
            "no_config" => M::ArgNoConfig,
            _ => return a,
        };
        a.help(t(m))
    })
}

fn localized_command() -> clap::Command {
    // Later occurrences of an option override earlier ones (config file first).
    let cmd = localize_run_args(Cli::command().about(t(M::About)).args_override_self(true));
    cmd.mut_subcommand("gui", |s| localize_run_args(s.about(t(M::CmdGui)).args_override_self(true)))
        .mut_subcommand("decode", |s| localize_run_args(s.about(t(M::CmdDecode)).args_override_self(true)))
        .mut_subcommand("gen", |s| {
            s.about(t(M::CmdGen)).mut_args(|a| {
                let m = match a.get_id().as_str() {
                    "out" => M::GenOut,
                    "rate" => M::ArgRate,
                    "center" => M::GenCenter,
                    "seconds" => M::GenSeconds,
                    "noise" => M::GenNoise,
                    "snr_offset" => M::GenSnrOffset,
                    "format" => M::ArgFormat,
                    "seed" => M::GenSeed,
                    "lang" => M::ArgLang,
                    _ => return a,
                };
                a.help(t(m))
            })
        })
        .mut_subcommand("bench", |s| {
            s.about(t(M::CmdBench)).mut_args(|a| {
                let m = match a.get_id().as_str() {
                    "runs" => M::BenchRuns,
                    "seconds" => M::BenchSeconds,
                    "stations" => M::BenchStations,
                    "snr_min" => M::ArgSnrMin,
                    "snr_max" => M::ArgSnrMax,
                    "wpm_min" => M::ArgWpmMin,
                    "wpm_max" => M::ArgWpmMax,
                    "audio" => M::BenchAudio,
                    "json" => M::BenchJson,
                    "model" => M::ArgModel,
                    "decoder" => M::ArgDecoder,
                    "seed" => M::GenSeed,
                    "threads" => M::ArgThreads,
                    "lang" => M::ArgLang,
                    _ => return a,
                };
                a.help(t(m))
            })
        })
        .mut_subcommand("dataset", |s| {
            s.about(t(M::CmdDataset)).mut_args(|a| {
                let m = match a.get_id().as_str() {
                    "out" => M::DatasetOut,
                    "count" => M::DatasetCount,
                    "snr_min" => M::ArgSnrMin,
                    "snr_max" => M::ArgSnrMax,
                    "wpm_min" => M::ArgWpmMin,
                    "wpm_max" => M::ArgWpmMax,
                    "seed" => M::GenSeed,
                    "threads" => M::ArgThreads,
                    "lang" => M::ArgLang,
                    _ => return a,
                };
                a.help(t(m))
            })
        })
}

fn main() {
    let args = prepare_args();
    let matches = localized_command().get_matches_from(args);
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    if let Err(e) = run(cli) {
        eprintln!("{e:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.cmd {
        Some(Cmd::Gen(g)) => {
            let mut stations = siggen::default_stations();
            for s in stations.iter_mut() {
                s.snr_db += g.snr_offset;
            }
            let mut out: Box<dyn std::io::Write> = if g.out == "-" {
                Box::new(std::io::BufWriter::new(std::io::stdout().lock()))
            } else {
                Box::new(std::io::BufWriter::new(std::fs::File::create(&g.out)?))
            };
            siggen::generate(&mut out, &stations, g.rate, g.center * 1e3, g.seconds, g.noise, g.format, g.seed)
        }
        Some(Cmd::Bench(b)) => {
            analyzer::set_bayes(b.decoder == DecoderArg::Bayes);
            let cfg = bench::BenchCfg {
                runs: b.runs,
                seconds: b.seconds,
                stations: b.stations.max(1),
                snr: (b.snr_min, b.snr_max),
                wpm: (b.wpm_min, b.wpm_max),
                seed: b.seed,
                audio: b.audio,
                threads: threads(b.threads),
                neural: load_model(b.model.as_deref())?,
            };
            print!("{}", bench::run(&cfg, b.json.as_deref())?);
            Ok(())
        }
        Some(Cmd::NnServer(s)) => nnremote::serve(&s.listen, Arc::new(neural::Model::load(&s.model)?)),
        Some(Cmd::DatasetReal(d)) => {
            let n = anyhow::Context::with_context(spots::load_scp(&d.scp), || d.scp.display().to_string())?;
            eprintln!("MASTER.SCP: {n} calls");
            let rbn = d.rbn.as_deref().map(dataset_real::Rbn::load).transpose()?;
            let cfg = dataset_real::RealCfg { span_hz: d.span * 1e3, min_conf: d.min_conf, min_snr: d.min_snr, rbn };
            dataset_real::run(&d.file, &d.out, &cfg)
        }
        Some(Cmd::Words(w)) => {
            analyzer::set_bayes(w.decoder == DecoderArg::Bayes);
            let mut out = std::io::BufWriter::new(std::io::stdout().lock());
            words::from_file(&w.file, w.span * 1e3, w.skip, w.seconds, &mut out)?;
            Ok(std::io::Write::flush(&mut out)?)
        }
        Some(Cmd::Dataset(d)) => {
            let cfg = dataset::DatasetCfg {
                count: d.count,
                snr: (d.snr_min, d.snr_max),
                wpm: (d.wpm_min, d.wpm_max),
                seed: d.seed,
                threads: threads(d.threads),
            };
            dataset::run(&cfg, &d.out)
        }
        Some(Cmd::Decode(r)) => {
            r.load_scp();
            decode(r)
        }
        Some(Cmd::Gui(r)) => {
            r.load_scp();
            gui::run(r)
        }
        None => {
            cli.run.load_scp();
            gui::run(cli.run)
        }
    }
}

/// Start the web dashboard if `--http-port` is set.
fn start_web(r: &RunArgs, bands: Vec<web::Band>) {
    if r.words_port != 0 {
        match words::serve(r.words_port, bands.iter().map(|b| b.shared.clone()).collect()) {
            Ok(p) => eprintln!("Words: port {p}"),
            Err(e) => eprintln!("Words: port {}: {e}", r.words_port),
        }
    }
    if r.audio_port != 0 {
        match listen::serve(r.audio_port, bands.iter().map(|b| b.shared.clone()).collect()) {
            Ok(p) => eprintln!("Audio: port {p}"),
            Err(e) => eprintln!("Audio: port {}: {e}", r.audio_port),
        }
    }
    if r.http_port == 0 {
        return;
    }
    match web::start(r.http_port, format!("{}-#", r.mycall.to_uppercase()), bands) {
        Ok(()) => eprintln!("Web: http://0.0.0.0:{}/", r.http_port),
        Err(e) => eprintln!("Web: port {}: {e}", r.http_port),
    }
}

/// Live decoding of several bands on a Hermes Lite 2, one receiver and one
/// engine each; the spots of all go to the same printer and cluster.
fn decode_bands(
    r: RunArgs,
    cfg: engine::EngineConfig,
    stx: crossbeam_channel::Sender<spots::Spot>,
    printer: std::thread::JoinHandle<()>,
    cluster: Option<cluster::Cluster>,
) -> Result<()> {
    let SourceKind::Hl2(hl2_cfg) = &cfg.source else { unreachable!() };
    let freqs: Vec<f64> = r.bands.iter().map(|f| f * 1e3).collect();
    let tx = (r.tx_port != 0).then(|| transmit::Transmitter::new(r.tx_drive));
    anyhow::ensure!(tx.is_none() || hl2_cfg.n2adr, "--tx-port: not without the filters (--hl2-no-filters)");
    let (streams, dev) = hl2::open_multi(hl2_cfg, cfg.rate, &freqs, tx.clone())?;
    eprintln!("HL2: {}", dev.describe());
    let mut engines = Vec::new();
    let mut shareds = Vec::new();
    for (f, s) in freqs.iter().zip(streams) {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let mut c = cfg.clone();
        c.band_center_hz = *f;
        c.input_center_hz = *f;
        // One recording per band: iq.cs16 -> iq_7028.cs16.
        c.record = cfg.record.as_ref().map(|p| band_file(p, *f));
        engines.push(Engine::start_with(c, shared.clone(), Some(stx.clone()), Some(Box::new(s)))?);
        eprintln!("{}", shared.lock().unwrap().status);
        shareds.push(shared);
    }
    drop(stx);
    start_web(&r, r.bands.iter().zip(&shareds).map(|(f, s)| web::Band { label: format!("{f:.1}"), shared: s.clone() }).collect());
    let segments = |shareds: &[Arc<Mutex<Shared>>]| {
        if let Some(c) = &cluster {
            c.set_segments(shareds.iter().map(|s| s.lock().unwrap().freq_range).collect());
        }
    };
    segments(&shareds);
    interrupt::install();
    if let Some(tx) = &tx {
        let bands = shareds.clone();
        let heard = move |hz: f64| bands.iter().any(|s| {
            let (lo, hi) = s.lock().unwrap().freq_range;
            (lo..=hi).contains(&hz)
        });
        let port = transmit::serve(r.tx_port, tx.clone(), heard).with_context(|| format!("--tx-port {}", r.tx_port))?;
        eprintln!("TX: port {port} of this computer, {}", if r.tx_drive == 0 { "rehearsal only".into() } else { format!("drive {}: TRANSMITS", r.tx_drive) });
    }
    let mut ticks = 0u32;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let lost = shareds.iter().any(|s| s.lock().unwrap().finished);
        if interrupt::requested() || lost {
            if let Some(tx) = &tx {
                tx.close();
            }
            for e in engines {
                e.stop();
            }
            let _ = printer.join();
            anyhow::ensure!(!lost, "input stopped");
            return Ok(());
        }
        ticks += 1;
        if ticks % 100 != 0 {
            continue;
        }
        segments(&shareds);
        for (f, s) in r.bands.iter().zip(&shareds) {
            let sh = s.lock().unwrap();
            let load = format!("{:.0}", sh.dsp_load * 100.0);
            eprintln!("{f:.1} kHz: {}  {}", tf(M::LiveSummary, &[&sh.channels.len(), &load]), sh.status);
        }
    }
}

/// `iq.cs16` for the band centred on 7028 kHz: `iq_7028.cs16`.
fn band_file(p: &std::path::Path, hz: f64) -> PathBuf {
    let stem = p.file_stem().unwrap_or_default().to_string_lossy();
    let ext = p.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    p.with_file_name(format!("{stem}_{}{ext}", hz / 1e3))
}

#[cfg(test)]
mod band_file_tests {
    #[test]
    fn one_file_per_band() {
        let f = |hz| super::band_file(std::path::Path::new("/r/iq.cs16"), hz).display().to_string();
        assert_eq!((f(7_028e3), f(3_537.5e3)), ("/r/iq_7028.cs16".into(), "/r/iq_3537.5.cs16".into()));
    }
}

/// Ctrl-C / SIGTERM sets a flag instead of killing the process.
mod interrupt {
    use std::sync::atomic::{AtomicBool, Ordering};
    static STOP: AtomicBool = AtomicBool::new(false);

    #[cfg(unix)]
    extern "C" fn on_signal(_: libc::c_int) {
        STOP.store(true, Ordering::Relaxed);
    }

    pub fn install() {
        #[cfg(unix)]
        unsafe {
            let h = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
            libc::signal(libc::SIGINT, h);
            libc::signal(libc::SIGTERM, h);
        }
    }

    pub fn requested() -> bool {
        STOP.load(Ordering::Relaxed)
    }
}

fn decode(r: RunArgs) -> Result<()> {
    let cfg = r.engine_config()?;
    let shared = Arc::new(Mutex::new(Shared::default()));
    let (stx, srx) = crossbeam_channel::unbounded::<spots::Spot>();
    let cluster = if r.telnet_port != 0 {
        match cluster::Cluster::start(r.telnet_port, &r.station()) {
            Ok(c) => {
                eprintln!("{}", tf(M::TelnetListening, &[&r.telnet_port, &c.node_call()]));
                Some(c)
            }
            Err(e) => {
                eprintln!("{}", tf(M::TelnetOpenErr, &[&r.telnet_port, &e]));
                None
            }
        }
    } else {
        None
    };
    let mycall = format!("{}-#", r.mycall.to_uppercase());
    let cluster_seg = cluster.clone();
    let cluster_bands = cluster.clone();
    let set_segment = |sh: &Shared| {
        if let Some(c) = &cluster_seg {
            c.set_segment(sh.freq_range.0, sh.freq_range.1);
        }
    };
    let uploader = r.uploader();
    let printer = std::thread::spawn(move || {
        for s in srx {
            println!("{}", s.cluster_line(&mycall));
            if let Some(c) = &cluster {
                c.add_skimmer_spot(&s);
            }
            if let Some(u) = &uploader {
                u.send(&s);
            }
        }
    });
    anyhow::ensure!(r.tx_port != 0 || r.tx_drive == 0, "--tx-drive needs --tx-port");
    anyhow::ensure!(r.tx_port == 0 || (r.source == SourceArg::Hl2 && !r.bands.is_empty()), "--tx-port: with --source hl2 and --bands");
    if r.bands.len() > 1 || (r.bands.len() == 1 && r.source == SourceArg::Hl2) {
        anyhow::ensure!(r.source == SourceArg::Hl2, "--bands: --source hl2 only");
        anyhow::ensure!(r.record_split.is_none(), "--bands: --record-split is not supported");
        anyhow::ensure!(r.bands.len() <= hl2::MAX_RX, "--bands: at most {} bands", hl2::MAX_RX);
        drop(cluster_seg);
        return decode_bands(r, cfg, stx, printer, cluster_bands);
    }
    let engine = Engine::start(cfg, shared.clone(), Some(stx))?;
    start_web(&r, vec![web::Band { label: format!("{:.1}", r.freq), shared: shared.clone() }]);
    set_segment(&shared.lock().unwrap());
    eprintln!("{}", shared.lock().unwrap().status);
    if r.live() {
        // Live: print a channel summary every 10 s until Ctrl-C, then stop
        // cleanly (the recording is completed, the HL2 is told to stop).
        interrupt::install();
        let mut ticks = 0u32;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(100));
            if interrupt::requested() {
                engine.stop();
                let _ = printer.join();
                return Ok(());
            }
            // The receiver went away (HL2 unreachable, SDR unplugged): exit
            // with an error so that a service manager starts us again,
            // instead of running on without input.
            if shared.lock().unwrap().finished {
                let status = shared.lock().unwrap().status.clone();
                engine.stop();
                let _ = printer.join();
                anyhow::bail!("input stopped: {status}");
            }
            ticks += 1;
            if !ticks.is_multiple_of(100) {
                continue;
            }
            let sh = shared.lock().unwrap();
            set_segment(&sh);
            let load = format!("{:.0}", sh.dsp_load * 100.0);
            eprintln!("{}", tf(M::LiveSummary, &[&sh.channels.len(), &load]));
            if !sh.rig.is_empty() {
                eprintln!("TRX: {}", sh.rig);
            }
            for c in &sh.channels {
                let t = spots::readable_tail(&c.text, 60);
                eprintln!("{:9.2} {:3.0}wpm {:3.0}dB  {}", c.freq_hz / 1e3, c.wpm, c.snr_db, t);
            }
        }
    }
    engine.wait();
    let _ = printer.join();
    let sh = shared.lock().unwrap();
    println!("\n{}", tf(M::ChannelsHeader, &[&sh.channels.len()]));
    for c in &sh.channels {
        let t = spots::readable_tail(&c.text, 90);
        println!("{:9.2} kHz {:3.0} WPM {:3.0} dB | {}", c.freq_hz / 1e3, c.wpm, c.snr_db, t.trim());
    }
    Ok(())
}
