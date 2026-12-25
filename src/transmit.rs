//! Sending CW with the Hermes Lite 2 the skimmer receives with
//! (`--tx-port`), for a program that an operator sits at. Off unless asked
//! for, and without `--tx-drive` it only rehearses: everything runs, but the
//! radio is never told to transmit. Not tried on the air yet.
//!
//! Commands are lines of text over TCP, from this computer only (from another
//! one: an ssh tunnel):
//!
//!   send 7025100 28 SQ5TK      frequency [Hz], words per minute, text
//!   stop
//!
//! Answers: `ready 0` (the drive) on connecting; `sending 2.9` (seconds),
//! then `done 4.8 W SWR 1.3`, `done rehearsal`, `stopped` or `error ...`.
//! One text at a time. Whoever began it and goes away ends it.

use crate::hl2::n2adr_oc;
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Sample rate of the transmitter.
const RATE: usize = 48_000;
/// Samples in one of the two frames of a packet.
pub const FRAME: usize = 63;
const AMPLITUDE: f64 = 32_000.0;
/// Rise and fall of a mark [s].
const EDGE: f64 = 0.005;
/// The filter relays switch this long before the transmitter does [samples].
const LEAD: usize = RATE * 30 / 1000;
/// Silence with the transmitter on, before and after the text: the drive has
/// to arrive, and the radio's buffer has to run empty.
const HEAD: usize = RATE * 30 / 1000;
const TAIL: usize = RATE * 60 / 1000;
/// No text takes longer [s].
const LONGEST: f64 = 25.0;
/// The radio has missed so much of the text by then that it is given up.
const GAP: Duration = Duration::from_millis(80);
/// Power and SWR are looked at this often [samples].
const WINDOW: usize = RATE / 10;
/// Twice in a row above this ends the transmission.
const MAX_SWR: f64 = 3.0;
/// Readings of the power meter below this say nothing about the SWR.
const MIN_CODE: u16 = 150;
/// The radio switches off by itself at 55 [degrees C].
const MAX_TEMP: f64 = 50.0;

/// Bands of IARU region 1 [kHz].
const BANDS: [(f64, f64); 9] = [
    (1810.0, 2000.0),
    (3500.0, 3800.0),
    (7000.0, 7200.0),
    (10_100.0, 10_150.0),
    (14_000.0, 14_350.0),
    (18_068.0, 18_168.0),
    (21_000.0, 21_450.0),
    (24_890.0, 24_990.0),
    (28_000.0, 29_700.0),
];
/// Beacons of the NCDXF [kHz], left alone with this much room.
const BEACONS: [f64; 5] = [14_100.0, 18_110.0, 21_150.0, 24_930.0, 28_200.0];
const BEACON_ROOM: f64 = 0.5;

/// Power meter of the E3 filter board: reading, watts (from Quisk).
const WATTS: [(f64, f64); 15] = [
    (0.0, 0.0),
    (25.9, 0.00255),
    (101.0, 0.01275),
    (265.3, 0.0506),
    (647.9, 0.2165),
    (1196.6, 0.6655),
    (1603.7, 1.1557),
    (2012.3, 1.8119),
    (2616.8, 3.0086),
    (3173.8, 4.3927),
    (3382.8, 4.9791),
    (3721.1, 6.0248),
    (4093.2, 7.2899),
    (4502.5, 8.8208),
    (4952.7, 10.6732),
];

fn watts(code: u16) -> f64 {
    let x = code as f64;
    let w = WATTS.windows(2).find(|w| x <= w[1].0).unwrap_or(&WATTS[WATTS.len() - 2..]);
    w[0].1 + (x - w[0].0) / (w[1].0 - w[0].0) * (w[1].1 - w[0].1)
}

/// From the peaks of both directions; which is which depends on how the
/// board is built.
fn swr(a: u16, b: u16) -> f64 {
    let g = (watts(a.min(b)) / watts(a.max(b)).max(1e-9)).sqrt().min(0.999);
    (1.0 + g) / (1.0 - g)
}

/// The keyed carrier, in samples, with the silence around it.
fn envelope(text: &str, wpm: f64) -> Result<Vec<i16>, String> {
    if !(5.0..=60.0).contains(&wpm) {
        return Err("5 to 60 WPM".into());
    }
    if text.is_empty() || text.len() > 50 || !text.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || " /?".contains(c)) {
        return Err("the text: up to 50 letters, digits, spaces, / and ?".into());
    }
    let dot = 1.2 / wpm;
    // Marks as begin and end, in dots.
    let (mut at, mut marks) = (0.0, Vec::new());
    for c in text.chars() {
        match crate::morse::encode(c) {
            Some(code) => {
                for e in code.chars() {
                    let long = if e == '-' { 3.0 } else { 1.0 };
                    marks.push((at, at + long));
                    at += long + 1.0;
                }
                at += 2.0;
            }
            None => at += 4.0,
        }
    }
    let secs = marks.last().map_or(0.0, |m| m.1) * dot;
    if secs == 0.0 || secs > LONGEST {
        return Err(format!("the text takes {secs:.0} s, {LONGEST} at most"));
    }
    let edge = (EDGE * RATE as f64) as usize;
    let mut v = vec![0i16; HEAD + (secs * RATE as f64) as usize + edge + 1 + TAIL];
    for (a, b) in marks {
        let [a, b] = [a, b].map(|x| HEAD + (x * dot * RATE as f64) as usize);
        for (k, s) in v[a..b + edge].iter_mut().enumerate() {
            let up = (k as f64 / edge as f64).min(1.0);
            let down = ((b + edge - a - k) as f64 / edge as f64).min(1.0);
            // The lowest bit has a meaning of its own in this radio.
            *s = (AMPLITUDE * (0.5 - 0.5 * (std::f64::consts::PI * up.min(down)).cos())) as i16 & !1;
        }
    }
    Ok(v)
}

struct Job {
    id: u64,
    freq: u32,
    env: Vec<i16>,
    /// Samples since the filters were switched.
    pos: usize,
    stop: Option<String>,
    /// Highest readings of the present window, both directions.
    peak: [u16; 2],
    window: usize,
    bad: u32,
    /// Of the window with the most power: both readings.
    best: [u16; 2],
}

struct State {
    job: Option<Job>,
    /// How the last ones ended.
    ended: Vec<(u64, String)>,
    ids: u64,
    last: Instant,
    closing: bool,
}

/// What the registers have to say while a text is sent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tx {
    pub on: bool,
    freq: u32,
    drive: u8,
}

impl Tx {
    /// The register as it is during the transmission.
    pub fn patch(self, mut r: [u8; 5]) -> [u8; 5] {
        let f = self.freq.to_be_bytes();
        match r[0] >> 1 {
            0x00 => r[2] = n2adr_oc(self.freq as f64) << 1,
            0x01 => r[1..].copy_from_slice(&f),
            // Drive in the upper four bits, bit 19: power amplifier.
            0x09 if self.on => r[1..].copy_from_slice(&[self.drive << 4, 0x08, 0, 0]),
            _ => {}
        }
        r[0] |= self.on as u8; // MOX
        r
    }
}

pub struct Transmitter {
    /// 1 to 15; 0: rehearse.
    drive: u8,
    state: Mutex<State>,
}

impl Transmitter {
    pub fn new(drive: u8) -> Arc<Transmitter> {
        let state = State { job: None, ended: Vec::new(), ids: 0, last: Instant::now(), closing: false };
        Arc::new(Transmitter { drive: drive.min(15), state: Mutex::new(state) })
    }

    /// Registers that matter for transmitting only; none when rehearsing.
    pub fn registers(&self) -> Vec<[u8; 5]> {
        if self.drive == 0 {
            return Vec::new();
        }
        vec![
            // 0x0e: LNA gain while transmitting: the lowest, -12 dB.
            [0x0e << 1, 0, 0, 0xC0, 0],
            // 0x17: PTT hang 4 ms, transmit buffer 20 ms.
            [0x17 << 1, 0, 0, 4, 20],
        ]
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        // A panic elsewhere must not keep the transmitter on.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Begin; its number and how long it takes [s].
    fn send(&self, freq: f64, wpm: f64, text: &str) -> Result<(u64, f64), String> {
        let khz = freq / 1e3;
        if !BANDS.iter().any(|b| (b.0..=b.1).contains(&khz)) {
            return Err(format!("{khz:.2} kHz is in no amateur band"));
        }
        if BEACONS.iter().any(|b| (b - khz).abs() <= BEACON_ROOM) {
            return Err(format!("{khz:.2} kHz belongs to the beacons"));
        }
        let env = envelope(text, wpm)?;
        let secs = (LEAD + env.len()) as f64 / RATE as f64;
        let mut s = self.lock();
        if s.closing {
            return Err("the skimmer ends".into());
        }
        if s.job.is_some() {
            return Err("still sending".into());
        }
        if s.last.elapsed() > GAP {
            return Err("no connection to the radio".into());
        }
        s.ids += 1;
        let id = s.ids;
        s.job = Some(Job { id, freq: freq.round() as u32, env, pos: 0, stop: None, peak: [0; 2], window: 0, bad: 0, best: [0; 2] });
        Ok((id, secs))
    }

    /// End the transmission, any (`None`) or this one.
    pub fn stop(&self, id: Option<u64>) {
        if let Some(j) = &mut self.lock().job
            && id.is_none_or(|i| i == j.id)
        {
            j.stop.get_or_insert("stopped".into());
        }
    }

    /// The program ends: no more transmissions, and none left on.
    pub fn close(&self) {
        self.lock().closing = true;
        self.stop(None);
        let end = Instant::now() + Duration::from_millis(300);
        while self.lock().job.is_some() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn ended(&self, id: u64) -> Option<String> {
        let mut s = self.lock();
        let i = s.ended.iter().position(|e| e.0 == id)?;
        Some(s.ended.remove(i).1)
    }

    /// The next frame for the radio: samples into `data` (left, right, I, Q,
    /// 16 bits each, all zero before) and what the registers need.
    pub fn frame(&self, data: &mut [u8]) -> Option<Tx> {
        let mut s = self.lock();
        let gap = s.last.elapsed();
        s.last = Instant::now();
        let j = s.job.as_mut()?;
        if gap > GAP {
            j.stop.get_or_insert(format!("error the connection to the radio paused for {} ms", gap.as_millis()));
        }
        let over = j.pos >= LEAD + j.env.len();
        if j.stop.is_some() || over {
            let j = s.job.take()?;
            let text = j.stop.unwrap_or_else(|| {
                if self.drive == 0 {
                    "done rehearsal".into()
                } else if j.best[0].max(j.best[1]) < MIN_CODE {
                    "done, no power measured".into()
                } else {
                    format!("done {:.1} W SWR {:.1}", watts(j.best[0].max(j.best[1])), swr(j.best[0], j.best[1]))
                }
            });
            s.ended.push((j.id, text));
            // Of clients that have gone.
            let extra = s.ended.len().saturating_sub(20);
            s.ended.drain(..extra);
            return None;
        }
        let on = j.pos >= LEAD;
        if on && self.drive > 0 {
            for (k, v) in j.env[j.pos - LEAD..].iter().take(FRAME).enumerate() {
                data[8 * k + 4..8 * k + 6].copy_from_slice(&v.to_be_bytes());
            }
            if j.pos / WINDOW != j.window {
                j.window = j.pos / WINDOW;
                let p = std::mem::take(&mut j.peak);
                if p[0].max(p[1]) >= MIN_CODE {
                    if p[0].max(p[1]) > j.best[0].max(j.best[1]) {
                        j.best = p;
                    }
                    let r = swr(p[0], p[1]);
                    j.bad = if r > MAX_SWR { j.bad + 1 } else { 0 };
                    if j.bad >= 2 {
                        j.stop.get_or_insert(format!("error SWR {r:.1}, {:.1} W: stopped", watts(p[0].max(p[1]))));
                    }
                }
            }
        }
        j.pos += FRAME;
        // To keep the filters as they are is all a rehearsal needs.
        (self.drive > 0).then_some(Tx { on, freq: j.freq, drive: self.drive })
    }

    /// What the radio reports with every frame it sends: C0 to C4.
    pub fn report(&self, c: &[u8]) {
        // An answer to a command, not a report.
        if self.drive == 0 || c[0] & 0x80 != 0 {
            return;
        }
        let mut s = self.lock();
        let Some(j) = &mut s.job else { return };
        let v = |i: usize| u16::from_be_bytes([c[i], c[i + 1]]);
        match (c[0] >> 3) & 0x0f {
            1 => {
                let temp = (3.26 * v(1) as f64 / 4096.0 - 0.5) / 0.01;
                if temp > MAX_TEMP {
                    j.stop.get_or_insert(format!("error {temp:.0} degrees in the radio: stopped"));
                }
                j.peak[0] = j.peak[0].max(v(3));
            }
            2 => j.peak[1] = j.peak[1].max(v(1)),
            _ => {}
        }
    }
}

/// `Hz WPM text`.
fn parse(s: &str) -> Option<(f64, f64, &str)> {
    let (hz, rest) = s.trim().split_once(' ')?;
    let (wpm, text) = rest.trim_start().split_once(' ')?;
    Some((hz.parse().ok()?, wpm.parse().ok()?, text.trim()))
}

fn client(mut s: TcpStream, tx: &Transmitter, heard: &dyn Fn(f64) -> bool, mine: &mut Option<u64>) -> io::Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_millis(20)))?;
    s.set_write_timeout(Some(Duration::from_secs(1)))?;
    writeln!(s, "ready {}", tx.drive)?;
    let (mut line, mut buf) = (Vec::new(), [0u8; 256]);
    loop {
        let n = match s.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => n,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => 0,
            Err(e) => return Err(e),
        };
        for b in &buf[..n] {
            if *b != b'\n' {
                line.push(*b);
                if line.len() > 200 {
                    return Ok(());
                }
                continue;
            }
            let l = String::from_utf8_lossy(&std::mem::take(&mut line)).trim().to_string();
            match l.split_once(' ') {
                // Only its own.
                _ if l == "stop" => {
                    if mine.is_some() {
                        tx.stop(*mine);
                    }
                }
                Some(("send", rest)) => {
                    let r = match parse(rest) {
                        None => Err("send HZ WPM TEXT".into()),
                        Some((hz, _, _)) if !heard(hz) => Err(format!("{:.2} kHz is not received here", hz / 1e3)),
                        Some((hz, wpm, text)) => tx.send(hz, wpm, text),
                    };
                    match r {
                        Ok((id, secs)) => {
                            *mine = Some(id);
                            eprintln!("TX: {rest}{}", if tx.drive == 0 { " (rehearsal)" } else { "" });
                            writeln!(s, "sending {secs:.2}")?;
                        }
                        Err(e) => writeln!(s, "error {e}")?,
                    }
                }
                _ if l.is_empty() => {}
                _ => writeln!(s, "error unknown command")?,
            }
        }
        if let Some(end) = mine.and_then(|id| tx.ended(id)) {
            *mine = None;
            eprintln!("TX: {end}");
            writeln!(s, "{end}")?;
        }
    }
}

/// `heard`: whether a frequency is in a band received now.
pub fn serve(port: u16, tx: Arc<Transmitter>, heard: impl Fn(f64) -> bool + Send + Sync + 'static) -> io::Result<u16> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
    let port = listener.local_addr()?.port();
    let heard = Arc::new(heard);
    std::thread::spawn(move || {
        for s in listener.incoming().flatten() {
            let (tx, heard) = (tx.clone(), heard.clone());
            std::thread::spawn(move || {
                let mut mine = None;
                let _ = client(s, &tx, &*heard, &mut mine);
                if mine.is_some() {
                    tx.stop(mine);
                }
            });
        }
    });
    Ok(port)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames until the end: whether the transmitter was on, and I.
    fn play(tx: &Transmitter, mut each: impl FnMut(usize)) -> Vec<(Option<Tx>, Vec<i16>)> {
        let mut out = Vec::new();
        while tx.lock().job.is_some() {
            let mut d = [0u8; 8 * FRAME];
            let t = tx.frame(&mut d);
            let zero = |k: usize| d.iter().skip(k).step_by(8).all(|b| *b == 0);
            assert!([0, 1, 2, 3, 6, 7].into_iter().all(zero)); // no audio, no Q
            out.push((t, d.chunks_exact(8).map(|c| i16::from_be_bytes([c[4], c[5]])).collect()));
            each(out.len());
        }
        out
    }

    #[test]
    fn keys_what_was_asked_for() {
        let tx = Transmitter::new(8);
        let (id, secs) = tx.send(7_025_100.0, 24.0, "EA").unwrap(); // . .-
        let f = play(&tx, |_| ());
        assert!((f.len() as f64 * FRAME as f64 / RATE as f64 - secs).abs() < 0.005);
        let on: Vec<bool> = f.iter().map(|x| x.0.is_some_and(|t| t.on)).collect();
        // Off, on in one piece, off; nothing keyed while it is off.
        assert!(!on[0] && !on[on.len() - 1]);
        assert_eq!(on.windows(2).filter(|w| w[0] != w[1]).count(), 2);
        assert!(f.iter().all(|x| x.0.is_some_and(|t| t.on) || x.1.iter().all(|s| *s == 0)));
        let i: Vec<i16> = f.iter().flat_map(|x| x.1.clone()).collect();
        assert!(i.iter().all(|s| s & 1 == 0 && *s >= 0));
        // At half height a dot is 50 ms: mark lengths and spaces.
        let mut runs = vec![0usize];
        for w in i.windows(2) {
            *runs.last_mut().unwrap() += 1;
            if (w[0] > 16_000) != (w[1] > 16_000) {
                runs.push(0);
            }
        }
        let ms: Vec<usize> = runs[1..runs.len() - 1].iter().map(|n| (n + 24) / 48).collect();
        assert_eq!(ms, [50, 150, 50, 50, 150]);
        // The transmitter is on 30 ms before, and long enough after.
        let first = on.iter().position(|x| *x).unwrap() * FRAME;
        assert!(runs[0] - first >= HEAD - FRAME && runs[runs.len() - 1] > TAIL - 2 * FRAME);
        assert_eq!(tx.ended(id).unwrap(), "done, no power measured");
        // Afterwards all is as before.
        assert_eq!(tx.frame(&mut [0u8; 8 * FRAME]), None);
    }

    #[test]
    fn registers_while_sending() {
        let t = Tx { on: true, freq: 14_025_000, drive: 5 };
        let f = 14_025_000u32.to_be_bytes();
        assert_eq!(t.patch([0, 1, 0x44 << 1, 0, 4]), [1, 1, 0x48 << 1, 0, 4]);
        assert_eq!(t.patch([2, 0, 0, 0, 0]), [3, f[0], f[1], f[2], f[3]]);
        assert_eq!(t.patch([0x12, 0, 0, 0, 0]), [0x13, 0x50, 0x08, 0, 0]);
        // A receiver keeps its frequency.
        assert_eq!(t.patch([4, 9, 9, 9, 9]), [5, 9, 9, 9, 9]);
        // Before it is on: filters and frequency, no power.
        let t = Tx { on: false, ..t };
        assert_eq!(t.patch([0x12, 0, 0, 0, 0]), [0x12, 0, 0, 0, 0]);
        assert_eq!(t.patch([0, 1, 0, 0, 4]), [0, 1, 0x48 << 1, 0, 4]);
    }

    #[test]
    fn a_rehearsal_never_transmits() {
        let tx = Transmitter::new(0);
        assert!(tx.registers().is_empty());
        let (id, _) = tx.send(7_025e3, 30.0, "SQ5TK 5NN TT1").unwrap();
        assert!(play(&tx, |_| ()).iter().all(|(t, i)| t.is_none() && i.iter().all(|s| *s == 0)));
        assert_eq!(tx.ended(id).unwrap(), "done rehearsal");
    }

    #[test]
    fn what_is_refused() {
        let tx = Transmitter::new(1);
        for (hz, wpm, text) in [(7_300e3, 28.0, "K"), (14_100.3e3, 28.0, "K"), (7_025e3, 4.0, "K"), (7_025e3, 28.0, ""), (7_025e3, 28.0, " "), (7_025e3, 28.0, "a;b"), (7_025e3, 5.0, "0000000000 00000"), (f64::NAN, 28.0, "K"), (7_025e3, f64::NAN, "K")] {
            assert!(tx.send(hz, wpm, text).is_err(), "{hz} {wpm} {text}");
        }
        tx.send(7_025e3, 28.0, "K").unwrap();
        assert_eq!(tx.send(7_025e3, 28.0, "K").unwrap_err(), "still sending");
        tx.stop(None);
        tx.frame(&mut [0u8; 8 * FRAME]);
        std::thread::sleep(GAP + Duration::from_millis(20));
        assert_eq!(tx.send(7_025e3, 28.0, "K").unwrap_err(), "no connection to the radio");
        tx.close();
        assert_eq!(tx.send(7_025e3, 28.0, "K").unwrap_err(), "the skimmer ends");
    }

    /// Sends TTTT with these readings of the power meter; what came of it
    /// and how many frames were on.
    fn measured(fwd: u16, rev: u16, temp: u16) -> (String, usize) {
        let tx = Transmitter::new(15);
        let (id, _) = tx.send(7_025e3, 20.0, "TTTT").unwrap();
        let b = |v: u16| v.to_be_bytes();
        let f = play(&tx, |_| {
            tx.report(&[1 << 3, b(temp)[0], b(temp)[1], b(fwd)[0], b(fwd)[1]]);
            tx.report(&[2 << 3, b(rev)[0], b(rev)[1], 0, 0]);
            tx.report(&[0x80 | 1 << 3, 0xff, 0xff, 0xff, 0xff]); // no report
        });
        (tx.ended(id).unwrap(), f.iter().filter(|x| x.0.is_some_and(|t| t.on)).count() * FRAME * 1000 / RATE)
    }

    #[test]
    fn looks_at_power_swr_and_temperature() {
        assert_eq!(measured(3383, 500, 900).0, "done 5.0 W SWR 1.4");
        assert_eq!(measured(500, 3383, 900).0, "done 5.0 W SWR 1.4"); // built the other way
        let (s, ms) = measured(3383, 3000, 900);
        assert!(s.starts_with("error SWR") && ms < 300, "{s} {ms}");
        let (s, ms) = measured(3383, 500, 1400);
        assert!(s.starts_with("error 61 degrees") && ms < 10, "{s} {ms}");
        assert!((swr(1000, 0) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn stops_at_once_and_when_the_radio_is_not_fed() {
        let tx = Transmitter::new(1);
        let (id, _) = tx.send(7_025e3, 20.0, "TTTT").unwrap();
        let n = play(&tx, |n| if n == 100 { tx.stop(Some(id)) }).len();
        assert_eq!((n, tx.ended(id).unwrap().as_str()), (101, "stopped"));
        let (id, _) = tx.send(7_025e3, 20.0, "TTTT").unwrap();
        let f = play(&tx, |n| if n == 100 { std::thread::sleep(GAP + Duration::from_millis(20)) });
        assert_eq!((f.len(), f[100].0), (101, None));
        assert!(tx.ended(id).unwrap().starts_with("error the connection"));
    }

    #[test]
    fn over_the_network() {
        use std::io::{BufRead, BufReader};
        let tx = Transmitter::new(3);
        let port = serve(0, tx.clone(), |hz| hz < 7_055e3).unwrap();
        let radio = tx.clone();
        std::thread::spawn(move || {
            loop {
                radio.frame(&mut [0u8; 8 * FRAME]);
                std::thread::sleep(Duration::from_micros(1300));
            }
        });
        let connect = || {
            let s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut next = move || {
                let mut l = String::new();
                r.read_line(&mut l).unwrap();
                l.trim().to_string()
            };
            assert_eq!(next(), "ready 3");
            (s, next)
        };
        let (mut a, mut said) = connect();
        let mut ask = |a: &mut TcpStream, s: &str| {
            writeln!(a, "{s}").unwrap();
            said()
        };
        assert_eq!(ask(&mut a, "send 7100000 28 K"), "error 7100.00 kHz is not received here");
        assert_eq!(ask(&mut a, "send 7025000 28"), "error send HZ WPM TEXT");
        assert_eq!(ask(&mut a, "send 7025000 60 E"), "sending 0.15");
        assert_eq!(ask(&mut a, ""), "done, no power measured");
        assert!(ask(&mut a, "send 7025000 28 SQ5TK SQ5TK").starts_with("sending"));
        // Somebody else: neither sends nor stops it.
        let (mut b, mut other) = connect();
        writeln!(b, "send 7025000 28 K").unwrap();
        assert_eq!(other(), "error still sending");
        writeln!(b, "stop").unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(tx.lock().job.is_some());
        assert_eq!(ask(&mut a, "stop"), "stopped");
        assert!(ask(&mut a, "send 7025000 28 SQ5TK SQ5TK").starts_with("sending"));
        // Whoever goes away takes the transmission along.
        a.shutdown(std::net::Shutdown::Both).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        assert!(tx.lock().job.is_none());
    }
}
