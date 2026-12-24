//! Sends the skimmer's spots to a web service (`--spot-url`) as JSON:
//! `{"spots":[{"callsign":…,"frequency":<MHz>,"spotter":"CALL-#",
//! "spottedAt":…,"spotterLocator":…,"cq":…,"snr":…,"wpm":…}]}`.
//!
//! A thread of its own collects spots for a few seconds and posts them
//! together, so a slow or unreachable server never holds up decoding.

use crate::cluster::{civil, valid_grid};
use crate::spots::{as_callsign, Spot};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Spots are collected this long before they are sent.
const COLLECT: Duration = Duration::from_secs(5);
/// Longest wait between attempts while the server does not answer.
const MAX_DELAY: Duration = Duration::from_secs(300);
/// Only VHF and up is sent (from the 6 m band); HF spots are left out.
const MIN_FREQ_HZ: f64 = 50e6;
const TIMEOUT: Duration = Duration::from_secs(10);
/// Spots per request.
const BATCH: usize = 100;
/// Spots kept while the server is unreachable (the oldest are dropped).
const MAX_QUEUE: usize = 1000;

pub struct Uploader {
    tx: Option<Sender<Spot>>,
    thread: Option<std::thread::JoinHandle<()>>,
    enabled: AtomicBool,
}

struct Target {
    agent: ureq::Agent,
    url: String,
    auth: Option<(String, String)>,
    spotter: String,
    locator: String,
}

enum Failure {
    /// Worth another attempt (no connection, server error).
    Retry(String),
    /// The server refused the request; repeating it would not help.
    Refused(String),
}

impl Uploader {
    /// `auth` is a whole header, `Name: value`, or empty.
    pub fn start(url: &str, auth: &str, mycall: &str, grid: &str) -> Result<Uploader, String> {
        Self::start_with(url, auth, mycall, grid, COLLECT)
    }

    fn start_with(url: &str, auth: &str, mycall: &str, grid: &str, collect: Duration) -> Result<Uploader, String> {
        let (call, grid) = (mycall.trim().to_uppercase(), grid.trim());
        if !url.starts_with("https://") && !url.starts_with("http://") {
            return Err("spot-url must start with https:// or http://".into());
        }
        if !valid_spotter(&call) {
            return Err("mycall is not set to a callsign".into());
        }
        if !valid_grid(grid) {
            return Err("grid is not set to a 6-character locator".into());
        }
        let auth = match auth.trim() {
            "" => None,
            // The value is a secret: it must not appear in the message.
            a => match a.split_once(':') {
                Some((k, v)) if !k.trim().is_empty() && !v.trim().is_empty() => {
                    Some((k.trim().to_string(), v.trim().to_string()))
                }
                _ => return Err("spot-auth must be a header, `Name: value`".into()),
            },
        };
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(TIMEOUT))
            .http_status_as_error(false)
            // A redirect could carry the key to another server.
            .max_redirects(0)
            .user_agent(concat!("skimmer/", env!("CARGO_PKG_VERSION")))
            .build()
            .into();
        let target = Target {
            agent,
            url: url.to_string(),
            auth,
            spotter: format!("{call}-#"),
            locator: format!("{}{}", grid[..4].to_uppercase(), grid[4..].to_lowercase()),
        };
        let (tx, rx) = crossbeam_channel::unbounded();
        let thread = std::thread::Builder::new()
            .name("upload".into())
            .spawn(move || worker(&target, &rx, collect))
            .map_err(|e| e.to_string())?;
        Ok(Uploader { tx: Some(tx), thread: Some(thread), enabled: AtomicBool::new(true) })
    }

    /// Off while a recording is played back: its stations are not on the air.
    pub fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
    }

    pub fn send(&self, s: &Spot) {
        if s.freq_hz >= MIN_FREQ_HZ
            && self.enabled.load(Ordering::Relaxed)
            && let Some(tx) = &self.tx
        {
            let _ = tx.send(s.clone());
        }
    }
}

impl Drop for Uploader {
    /// Sends what is still waiting (one attempt per request).
    fn drop(&mut self) {
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// A callsign, or one with the number of the skimmer (`SQ5TK-2`) for
/// a station that runs more than one.
fn valid_spotter(call: &str) -> bool {
    let base = match call.split_once('-') {
        Some((base, n)) if matches!(n.len(), 1 | 2) && n.bytes().all(|b| b.is_ascii_digit()) => base,
        Some(_) => return false,
        None => call,
    };
    // `as_callsign` trims punctuation; the name is sent as it is written.
    as_callsign(base).as_deref() == Some(base)
}

fn worker(target: &Target, rx: &Receiver<Spot>, collect: Duration) {
    let mut queue: VecDeque<Spot> = VecDeque::new();
    let mut open = true;
    let mut delay = collect;
    // Last problem reported, so that a lasting one is logged once.
    let mut problem = String::new();
    let mut report = |p: String| {
        if p != problem {
            eprintln!("Spot upload: {}", if p.is_empty() { "OK" } else { p.as_str() });
            problem = p;
        }
    };
    loop {
        if queue.is_empty() {
            match rx.recv() {
                Ok(s) => queue.push_back(s),
                Err(_) => return,
            }
        }
        let deadline = Instant::now() + delay;
        while open {
            match rx.recv_deadline(deadline) {
                Ok(s) => {
                    queue.push_back(s);
                    if queue.len() > MAX_QUEUE {
                        queue.pop_front();
                    }
                }
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => open = false,
            }
        }
        let n = queue.len().min(BATCH);
        match target.post(queue.iter().take(n)) {
            Ok(()) => {
                queue.drain(..n);
                delay = collect;
                report(String::new());
            }
            Err(Failure::Refused(e)) => {
                queue.drain(..n);
                delay = collect;
                report(e);
            }
            Err(Failure::Retry(e)) => {
                report(e);
                if !open {
                    return;
                }
                delay = (delay * 2).min(MAX_DELAY);
            }
        }
    }
}

impl Target {
    fn post<'a>(&self, spots: impl Iterator<Item = &'a Spot>) -> Result<(), Failure> {
        let mut req = self.agent.post(&self.url).header("Content-Type", "application/json");
        if let Some((k, v)) = &self.auth {
            req = req.header(k, v);
        }
        let mut resp = req.send(self.json(spots)).map_err(|e| Failure::Retry(e.to_string()))?;
        let status = resp.status();
        if status.is_success() {
            return Ok(());
        }
        let body: String = resp
            .body_mut()
            .read_to_string()
            .unwrap_or_default()
            .chars()
            .filter(|c| !c.is_control())
            .take(300)
            .collect();
        let msg = format!("{status} {body}");
        Err(if status.is_server_error() || matches!(status.as_u16(), 408 | 429) {
            Failure::Retry(msg)
        } else {
            Failure::Refused(msg)
        })
    }

    /// Callsigns and the locator are plain ASCII letters, digits and `/`
    /// (checked where they are made), so nothing needs escaping.
    fn json<'a>(&self, spots: impl Iterator<Item = &'a Spot>) -> String {
        let mut o = String::from("{\"spots\":[");
        for (i, s) in spots.enumerate() {
            if i > 0 {
                o.push(',');
            }
            let _ = write!(
                o,
                "{{\"callsign\":\"{}\",\"frequency\":{:.4},\"spotter\":\"{}\",\"spottedAt\":\"{}\",\"spotterLocator\":\"{}\",\"cq\":{},\"snr\":{},\"wpm\":{}}}",
                s.call,
                s.freq_hz / 1e6,
                self.spotter,
                iso(s.unix_time),
                self.locator,
                s.cq,
                s.snr_db.round() as i32,
                s.wpm.round() as i32
            );
        }
        o.push_str("]}");
        o
    }
}

/// `2026-12-22T18:12:00Z` from a Unix time.
fn iso(t: u64) -> String {
    let (y, m, d) = civil(t);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", (t / 3600) % 24, (t / 60) % 60, t % 60)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn spot() -> Spot {
        Spot { freq_hz: 144_050_500.0, call: "SP5ABC/P".into(), snr_db: 12.2, wpm: 19.8, cq: true, unix_time: 1_797_963_120 }
    }

    /// Answers one request per status and returns the requests.
    fn server(statuses: &'static [&'static str]) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/spots", l.local_addr().unwrap());
        let h = std::thread::spawn(move || {
            let mut got = Vec::new();
            for st in statuses {
                let (mut s, _) = l.accept().unwrap();
                let (mut req, mut buf) = (Vec::new(), [0u8; 4096]);
                while !req.ends_with(b"]}") {
                    let n = s.read(&mut buf).unwrap();
                    assert!(n > 0, "request cut short");
                    req.extend_from_slice(&buf[..n]);
                }
                write!(s, "HTTP/1.1 {st}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                got.push(String::from_utf8(req).unwrap());
            }
            got
        });
        (url, h)
    }

    const JSON: &str = r#"{"spots":[{"callsign":"SP5ABC/P","frequency":144.0505,"spotter":"SQ5TK-#","spottedAt":"2026-12-22T18:12:00Z","spotterLocator":"KO02md","cq":true,"snr":12,"wpm":20}]}"#;

    #[test]
    fn posts_waiting_spots_on_drop() {
        let (url, h) = server(&["201 Created"]);
        let u = Uploader::start(&url, "X-Test: abc: d", "sq5tk", "KO02MD").unwrap();
        u.set_enabled(false);
        u.send(&spot());
        u.set_enabled(true);
        u.send(&Spot { freq_hz: 14_025_000.0, ..spot() }); // HF: not sent
        u.send(&spot());
        drop(u);
        let req = &h.join().unwrap()[0];
        assert!(req.starts_with("POST /spots "), "{req}");
        assert!(req.to_lowercase().contains("x-test: abc: d\r\n"), "{req}");
        assert_eq!(req.split_once("\r\n\r\n").unwrap().1, JSON);
    }

    #[test]
    fn repeats_after_server_error() {
        let (url, h) = server(&["503 Service Unavailable", "200 OK"]);
        let u = Uploader::start_with(&url, "", "SQ5TK", "KO02MD", Duration::from_millis(20)).unwrap();
        u.send(&spot());
        let got = h.join().unwrap();
        assert!(got.iter().all(|r| r.ends_with(JSON)));
        drop(u);
    }

    #[test]
    fn numbered_skimmer() {
        let (url, h) = server(&["200 OK"]);
        let u = Uploader::start(&url, "", "sq5tk-2", "KO02MD").unwrap();
        u.send(&spot());
        drop(u);
        assert!(h.join().unwrap()[0].contains(r#""spotter":"SQ5TK-2-#""#));
        for bad in ["SQ5TK-", "SQ5TK-X", "SQ5TK-123", "SQ5TK-1-2", "-1", "SQ5TK\""] {
            assert!(!valid_spotter(bad), "{bad}");
        }
    }

    #[test]
    fn settings_are_checked() {
        let start = |url, auth, call, grid| Uploader::start(url, auth, call, grid).err();
        assert!(start("ftp://x", "", "SQ5TK", "KO02MD").is_some());
        assert!(start("https://x", "", "SKIMMER", "KO02MD").is_some());
        assert!(start("https://x", "", "SQ5TK", "").is_some());
        let e = start("https://x", "tajne", "SQ5TK", "KO02MD").unwrap();
        assert!(!e.contains("tajne"));
    }
}
