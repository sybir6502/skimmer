//! A narrow receiver for every client that connects (`--audio-port`), so
//! that operators in the local network can each listen to another station
//! of the band the skimmer is decoding.
//!
//! The client sends a frequency in Hz as a line of text, any time; 0 stops.
//! It gets blocks: frequency [Hz], sample rate [Hz], number of samples n
//! (u32 each), then n pairs I, Q (f32), all little endian; 0 Hz in the
//! samples is that frequency. n = 0: it is not in a band received here.

use crate::dsp::Ddc;
use crate::engine::Shared;
use crossbeam_channel::{Receiver, RecvTimeoutError, bounded};
use num_complex::Complex32;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Sample rate to come near to [Hz].
const RATE: f64 = 8000.0;
const MAX_CLIENTS: usize = 16;

type Tap = (Receiver<Arc<Vec<Complex32>>>, Ddc);

fn tap(bands: &[Arc<Mutex<Shared>>], hz: f64) -> Option<Tap> {
    bands.iter().find_map(|b| {
        let mut sh = b.lock().unwrap();
        let (lo, hi) = sh.freq_range;
        let (rate, center) = sh.baseband;
        if rate <= 0.0 || !(lo..=hi).contains(&hz) {
            return None;
        }
        let (tx, rx) = bounded(64);
        sh.taps.push(tx);
        Some((rx, Ddc::new(rate, hz - center, (rate / RATE).round().max(1.0) as usize)))
    })
}

fn block(hz: u32, rate: f64, iq: &[Complex32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(12 + 8 * iq.len());
    for v in [hz, rate.round() as u32, iq.len() as u32] {
        b.extend(v.to_le_bytes());
    }
    for s in iq {
        b.extend(s.re.to_le_bytes());
        b.extend(s.im.to_le_bytes());
    }
    b
}

fn client(mut s: TcpStream, bands: &[Arc<Mutex<Shared>>]) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    // One that does not read is dropped.
    s.set_write_timeout(Some(Duration::from_secs(2)))?;
    let want = Arc::new(AtomicU32::new(0));
    let gone = Arc::new(AtomicBool::new(false));
    {
        let (want, gone) = (want.clone(), gone.clone());
        let mut r = BufReader::new(s.try_clone()?);
        std::thread::spawn(move || {
            let mut line = String::new();
            while let Ok(1..) = { line.clear(); r.by_ref().take(32).read_line(&mut line) } {
                match line.trim().parse::<f64>() {
                    Ok(hz) if (0.0..4e9).contains(&hz) => want.store(hz.round() as u32, Ordering::Relaxed),
                    _ => break,
                }
            }
            gone.store(true, Ordering::Relaxed);
        });
    }
    let mut now = 0;
    let mut from: Option<Tap> = None;
    let mut iq = Vec::new();
    let end = loop {
        if gone.load(Ordering::Relaxed) {
            break Ok(());
        }
        let hz = want.load(Ordering::Relaxed);
        if hz != now {
            now = hz;
            from = if hz > 0 { tap(bands, hz as f64) } else { None };
            if hz > 0 && from.is_none() && let Err(e) = s.write_all(&block(hz, RATE, &[])) {
                break Err(e);
            }
        }
        let Some((rx, ddc)) = &mut from else {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        };
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(b) => {
                iq.clear();
                ddc.process(&b, &mut iq);
                if !iq.is_empty() && let Err(e) = s.write_all(&block(now, ddc.out_rate, &iq)) {
                    break Err(e);
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            // The receiver has been retuned: look for the frequency again.
            Err(RecvTimeoutError::Disconnected) => {
                std::thread::sleep(Duration::from_millis(200));
                (now, from) = (0, None);
            }
        }
    };
    let _ = s.shutdown(std::net::Shutdown::Both);
    end
}

pub fn serve(port: u16, bands: Vec<Arc<Mutex<Shared>>>) -> std::io::Result<u16> {
    let listener = TcpListener::bind(("0.0.0.0", port))?;
    let port = listener.local_addr()?.port();
    let count = Arc::new(AtomicUsize::new(0));
    std::thread::spawn(move || {
        for s in listener.incoming().flatten() {
            if count.load(Ordering::Relaxed) >= MAX_CLIENTS {
                continue; // closes it
            }
            count.fetch_add(1, Ordering::Relaxed);
            let (bands, count) = (bands.clone(), count.clone());
            std::thread::spawn(move || {
                let _ = client(s, &bands);
                count.fetch_sub(1, Ordering::Relaxed);
            });
        }
    });
    Ok(port)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(s: &mut TcpStream) -> (u32, u32, Vec<Complex32>) {
        let mut h = [0; 12];
        s.read_exact(&mut h).unwrap();
        let v = |i: usize| u32::from_le_bytes(h[4 * i..4 * i + 4].try_into().unwrap());
        let mut b = vec![0; 8 * v(2) as usize];
        s.read_exact(&mut b).unwrap();
        let f = |c: &[u8]| f32::from_le_bytes(c.try_into().unwrap());
        (v(0), v(1), b.chunks_exact(8).map(|c| Complex32::new(f(&c[..4]), f(&c[4..]))).collect())
    }

    #[test]
    fn two_listeners_on_two_stations() {
        // Carriers 5 kHz above and 10 kHz below 7028 kHz.
        let sh = Arc::new(Mutex::new(Shared { freq_range: (7_001e3, 7_055e3), baseband: (64_000.0, 7_028e3), ..Shared::default() }));
        let port = serve(0, vec![sh.clone()]).unwrap();
        let connect = |hz: &str| {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            s.write_all(format!("{hz}\n").as_bytes()).unwrap();
            s
        };
        let mut a = connect("7033000");
        let mut b = connect("7018000");
        let mut none = connect("14020000");
        assert_eq!(read(&mut none), (14_020_000, 8000, vec![]));
        while sh.lock().unwrap().taps.len() < 2 {
            std::thread::sleep(Duration::from_millis(5));
        }
        let iq: Vec<Complex32> = (0..6400)
            .map(|n| {
                let c = |f: f64, a: f32| Complex32::from_polar(a, (std::f64::consts::TAU * f * n as f64 / 64_000.0) as f32);
                c(5000.0, 0.5) + c(-10_000.0, 0.1)
            })
            .collect();
        crate::engine::feed_taps(&mut sh.lock().unwrap(), &iq);
        for (s, hz, amp) in [(&mut a, 7_033_000, 0.5), (&mut b, 7_018_000, 0.1)] {
            let (f, rate, v) = read(s);
            assert_eq!((f, rate, v.len()), (hz, 8000, 800));
            let mean = v[200..].iter().sum::<Complex32>().norm() / 600.0;
            assert!((mean - amp).abs() < 0.01, "{mean}");
        }
        // A listener that has gone is forgotten.
        drop(a);
        std::thread::sleep(Duration::from_millis(400));
        crate::engine::feed_taps(&mut sh.lock().unwrap(), &iq);
        assert_eq!(sh.lock().unwrap().taps.len(), 1);
    }
}
