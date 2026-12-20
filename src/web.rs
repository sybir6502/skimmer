//! Read-only web dashboard (`--http-port`): spots, channels and the
//! waterfall of every decoded band, for watching a headless skimmer from a
//! browser. A plain HTTP/1.0 server on the standard library: one thread per
//! request, nothing can be changed through it.
//!
//! Routes: `/` the page; `/api/state?since=T` JSON (spots from unix time T
//! on); `/api/wf?b=N&since=G` waterfall rows of band N newer than row
//! generation G (binary: generation u64, width u32, rows u32, then the rows,
//! oldest first, one byte per bin).

use crate::engine::Shared;
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PAGE: &str = include_str!("web.html");
/// Waterfall rows sent at most per request (the page shows this many).
const WF_ROWS: usize = 300;
/// Spots per band sent at most per request.
const MAX_SPOTS: usize = 300;

pub struct Band {
    pub label: String,
    pub shared: Arc<Mutex<Shared>>,
}

struct Web {
    node: String,
    bands: Vec<Band>,
    started: Instant,
}

/// Serve the dashboard on `port` (all interfaces) in the background.
pub fn start(port: u16, node: String, bands: Vec<Band>) -> std::io::Result<()> {
    let listener = TcpListener::bind(("0.0.0.0", port))?;
    let web = Arc::new(Web { node, bands, started: Instant::now() });
    std::thread::Builder::new().name("web".into()).spawn(move || {
        for conn in listener.incoming().flatten() {
            let web = web.clone();
            let _ = std::thread::Builder::new().name("web-req".into()).spawn(move || {
                let _ = handle(&web, conn);
            });
        }
    })?;
    Ok(())
}

fn handle(web: &Web, mut s: TcpStream) -> std::io::Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut req = Vec::new();
    let mut buf = [0u8; 2048];
    while !req.windows(4).any(|w| w == b"\r\n\r\n") && req.len() < 16384 {
        let n = s.read(&mut buf)?;
        if n == 0 {
            break;
        }
        req.extend_from_slice(&buf[..n]);
    }
    let req = String::from_utf8_lossy(&req);
    let mut parts = req.lines().next().unwrap_or("").split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or("/"));
    if method != "GET" {
        return reply(&mut s, "405 Method Not Allowed", "text/plain", b"GET only\n");
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let param = |k: &str| -> u64 {
        query.split('&').find_map(|kv| kv.strip_prefix(k)?.strip_prefix('=')?.parse().ok()).unwrap_or(0)
    };
    match path {
        "/" | "/index.html" => reply(&mut s, "200 OK", "text/html; charset=utf-8", PAGE.as_bytes()),
        "/api/state" => reply(&mut s, "200 OK", "application/json", state_json(web, param("since")).as_bytes()),
        "/api/wf" => match web.bands.get(param("b") as usize) {
            Some(b) => reply(&mut s, "200 OK", "application/octet-stream", &waterfall(&b.shared, param("since"))),
            None => reply(&mut s, "404 Not Found", "text/plain", b"no such band\n"),
        },
        _ => reply(&mut s, "404 Not Found", "text/plain", b"not found\n"),
    }
}

fn reply(s: &mut TcpStream, status: &str, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.0 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes())?;
    s.write_all(body)
}

fn esc(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn state_json(web: &Web, since: u64) -> String {
    let mut o = String::with_capacity(16384);
    o.push_str("{\"node\":");
    esc(&mut o, &web.node);
    let _ = write!(
        o,
        ",\"uptime\":{},\"lost\":{},\"bands\":[",
        web.started.elapsed().as_secs(),
        crate::hl2::LOST.load(std::sync::atomic::Ordering::Relaxed)
    );
    for (i, b) in web.bands.iter().enumerate() {
        let sh = b.shared.lock().unwrap();
        if i > 0 {
            o.push(',');
        }
        o.push_str("{\"label\":");
        esc(&mut o, &b.label);
        let _ = write!(
            o,
            ",\"lo\":{:.1},\"hi\":{:.1},\"load\":{:.3},\"running\":{},\"status\":",
            sh.freq_range.0 / 1e3,
            sh.freq_range.1 / 1e3,
            sh.dsp_load,
            sh.running
        );
        esc(&mut o, &sh.status);
        o.push_str(",\"channels\":[");
        let mut chans: Vec<_> = sh.channels.iter().collect();
        chans.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
        for (k, c) in chans.iter().enumerate() {
            if k > 0 {
                o.push(',');
            }
            let text: String = {
                let t = c.text.trim_end();
                let n = t.chars().count();
                t.chars().skip(n.saturating_sub(48)).collect()
            };
            let _ = write!(o, "{{\"f\":{:.2},\"wpm\":{:.0},\"snr\":{:.0},\"quiet\":{:.0},\"call\":", c.freq_hz / 1e3, c.wpm, c.snr_db, c.quiet_s);
            esc(&mut o, c.call.as_deref().unwrap_or(""));
            o.push_str(",\"text\":");
            esc(&mut o, &text);
            o.push('}');
        }
        o.push_str("],\"spots\":[");
        // `spots` is newest first.
        for (k, s) in sh.spots.iter().take_while(|s| s.unix_time >= since).take(MAX_SPOTS).enumerate() {
            if k > 0 {
                o.push(',');
            }
            let _ = write!(o, "{{\"t\":{},\"f\":{:.1},\"snr\":{:.0},\"wpm\":{:.0},\"cq\":{},\"call\":", s.unix_time, s.freq_hz / 1e3, s.snr_db, s.wpm, s.cq);
            esc(&mut o, &s.call);
            o.push('}');
        }
        o.push_str("]}");
    }
    o.push_str("]}");
    o
}

/// Rows of the analyzer's waterfall merged into one sent (maximum): the
/// page then spans 30 s, as the desktop one does.
const WF_MERGE: u64 = 4;

fn waterfall(shared: &Mutex<Shared>, since: u64) -> Vec<u8> {
    let sh = shared.lock().unwrap();
    // Only whole groups of `WF_MERGE` rows; `since` is a group boundary.
    let generation = sh.wf_generation / WF_MERGE * WF_MERGE;
    let since = since / WF_MERGE * WF_MERGE;
    let width = sh.waterfall.back().map_or(0, |r| r.len());
    let first_gen = sh.wf_generation + 1 - sh.waterfall.len() as u64; // generation of waterfall[0]
    let from = since.max(generation.saturating_sub(WF_ROWS as u64 * WF_MERGE)).max((first_gen - 1).div_ceil(WF_MERGE) * WF_MERGE);
    let mut rows: Vec<Vec<u8>> = Vec::new();
    let mut g = from;
    while g + WF_MERGE <= generation {
        let mut row = vec![0u8; width];
        for k in 1..=WF_MERGE {
            let idx = (g + k - first_gen) as usize;
            if let Some(r) = sh.waterfall.get(idx).filter(|r| r.len() == width) {
                for (o, &v) in row.iter_mut().zip(r) {
                    *o = (*o).max(v);
                }
            }
        }
        rows.push(row);
        g += WF_MERGE;
    }
    let mut out = Vec::with_capacity(16 + rows.len() * width);
    out.extend_from_slice(&generation.to_le_bytes());
    out.extend_from_slice(&(width as u32).to_le_bytes());
    out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    for r in rows {
        out.extend_from_slice(&r);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_escapes_and_waterfall_rows() {
        let mut o = String::new();
        esc(&mut o, "a\"b\\c\n");
        assert_eq!(o, r#""a\"b\\c\u000a""#);
        let sh = Mutex::new(Shared::default());
        {
            let mut s = sh.lock().unwrap();
            // Rows have generations 1..=10, value = generation.
            for g in 1..=10u8 {
                s.waterfall.push_back(vec![g; 3]);
                s.wf_generation += 1;
            }
        }
        let w = waterfall(&sh, 0);
        assert_eq!(u64::from_le_bytes(w[0..8].try_into().unwrap()), 8);
        assert_eq!(u32::from_le_bytes(w[8..12].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(w[12..16].try_into().unwrap()), 2);
        assert_eq!(&w[16..], &[4, 4, 4, 8, 8, 8]); // max of 1..=4 and 5..=8
        let w = waterfall(&sh, 4);
        assert_eq!(u32::from_le_bytes(w[12..16].try_into().unwrap()), 1);
        assert_eq!(&w[16..], &[8, 8, 8]);
    }
}
