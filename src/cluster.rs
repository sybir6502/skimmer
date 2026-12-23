//! Built-in DX cluster node with a DXSpider-style telnet interface.
//!
//! Users log in with their callsign, receive spots (from the skimmer and from
//! other users), post spots with `DX`, query history with `SH/DX`, filter by
//! band, and exchange messages with `TALK` / `ANNOUNCE`.

use crate::spots::{as_callsign, Spot};
use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_SPOTS: usize = 5000;
const DUPE_SECONDS: u64 = 600;
const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Amateur bands (kHz) understood by filters and `SH/DX ON <band>`.
const BANDS: &[(&str, f64, f64)] = &[
    ("160m", 1800.0, 2000.0),
    ("80m", 3500.0, 4000.0),
    ("60m", 5250.0, 5450.0),
    ("40m", 7000.0, 7300.0),
    ("30m", 10100.0, 10150.0),
    ("20m", 14000.0, 14350.0),
    ("17m", 18068.0, 18168.0),
    ("15m", 21000.0, 21450.0),
    ("12m", 24890.0, 24990.0),
    ("10m", 28000.0, 29700.0),
    ("6m", 50000.0, 54000.0),
    ("4m", 70000.0, 70500.0),
    ("2m", 144000.0, 148000.0),
    ("70cm", 430000.0, 440000.0),
    ("hf", 1800.0, 30000.0),
    ("vhf", 50000.0, 148000.0),
];

#[derive(Clone, Debug)]
pub struct ClusterSpot {
    pub freq_khz: f64,
    pub call: String,
    pub spotter: String,
    pub comment: String,
    pub unix_time: u64,
    /// Produced by the skimmer (not by a human).
    pub skimmer: bool,
}

impl ClusterSpot {
    pub fn hhmm(&self) -> String {
        hhmm(self.unix_time)
    }

    /// Standard `DX de` broadcast line.
    pub fn line(&self) -> String {
        format!(
            "DX de {:<10}{:>8.1}  {:<13}{:<31}{}Z",
            format!("{}:", self.spotter),
            self.freq_khz,
            self.call,
            truncate(&self.comment, 30),
            self.hhmm()
        )
    }

    /// `SH/DX` history line.
    fn history_line(&self) -> String {
        format!(
            "{:>9.1}  {:<12} {} {}Z {:<30} <{}>",
            self.freq_khz,
            self.call,
            date(self.unix_time),
            self.hhmm(),
            truncate(&self.comment, 30),
            self.spotter
        )
    }
}

/// A band range given by name (`40m`) or as `lo/hi` in kHz.
#[derive(Clone, Debug, PartialEq)]
struct Range {
    name: String,
    lo: f64,
    hi: f64,
}

fn parse_range(tok: &str) -> Option<Range> {
    let t = tok.to_lowercase();
    if let Some(&(n, lo, hi)) = BANDS.iter().find(|b| b.0 == t) {
        return Some(Range { name: n.into(), lo, hi });
    }
    let (a, b) = t.split_once('/')?;
    let (lo, hi) = (a.parse::<f64>().ok()?, b.parse::<f64>().ok()?);
    (lo < hi).then(|| Range { name: t.clone(), lo, hi })
}

fn parse_ranges(args: &[&str]) -> Result<Vec<Range>, String> {
    let mut out = Vec::new();
    for a in args.iter().flat_map(|a| a.split(',')).filter(|a| !a.is_empty()) {
        match parse_range(a) {
            Some(r) => out.push(r),
            None => return Err(format!("Unknown band '{a}'. Bands: {}", band_names())),
        }
    }
    Ok(out)
}

fn band_names() -> String {
    BANDS.iter().map(|b| b.0).collect::<Vec<_>>().join(", ")
}

#[derive(Clone, Debug)]
struct Filter {
    accept: Vec<Range>,
    reject: Vec<Range>,
    skimmer: bool,
    dx: bool,
    announce: bool,
}

impl Default for Filter {
    fn default() -> Self {
        Self { accept: Vec::new(), reject: Vec::new(), skimmer: true, dx: true, announce: true }
    }
}

impl Filter {
    fn passes(&self, s: &ClusterSpot) -> bool {
        if !self.dx || (s.skimmer && !self.skimmer) {
            return false;
        }
        let inside = |r: &Range| s.freq_khz >= r.lo && s.freq_khz <= r.hi;
        if !self.accept.is_empty() && !self.accept.iter().any(inside) {
            return false;
        }
        !self.reject.iter().any(inside)
    }

    fn describe(&self) -> String {
        let names = |v: &[Range]| v.iter().map(|r| r.name.clone()).collect::<Vec<_>>().join(",");
        let mut out = Vec::new();
        if !self.accept.is_empty() {
            out.push(format!("accept/spots on {}", names(&self.accept)));
        }
        if !self.reject.is_empty() {
            out.push(format!("reject/spots on {}", names(&self.reject)));
        }
        if out.is_empty() {
            out.push("no spot filters (all spots pass)".into());
        }
        out.push(format!("skimmer spots: {}", if self.skimmer { "on" } else { "off" }));
        out.push(format!("dx spots: {}", if self.dx { "on" } else { "off" }));
        out.push(format!("announcements: {}", if self.announce { "on" } else { "off" }));
        out.join("\r\n")
    }
}

struct User {
    id: u64,
    call: String,
    out: TcpStream,
    filter: Filter,
    since: u64,
}

/// Station details announced in the telnet greeting.
#[derive(Clone, Debug, Default)]
pub struct Station {
    pub call: String,
    pub name: String,
    pub qth: String,
    pub grid: String,
    /// Greeting in the format the RBN Aggregator recognises
    pub rbn_compat: bool,
}

struct Inner {
    node: String,
    station: Station,
    users: Mutex<Vec<User>>,
    spots: Mutex<VecDeque<ClusterSpot>>,
    next_id: AtomicU64,
    /// Frequency ranges being decoded (Hz), reported by SKIMMER/SETT.
    segments: Mutex<Vec<(f64, f64)>>,
}

/// Handle to the running cluster node (cheap to clone).
#[derive(Clone)]
pub struct Cluster(Arc<Inner>);

impl Cluster {
    /// Start listening on `port`. `node` is the node callsign (e.g. SP5XYZ).
    pub fn start(port: u16, station: &Station) -> io::Result<Cluster> {
        let listener = TcpListener::bind(("0.0.0.0", port))?;
        if station.rbn_compat && !valid_grid(station.grid.trim()) {
            eprintln!(
                "{}",
                crate::i18n::tf(crate::i18n::M::RbnCompatGrid, &[&station.grid.trim()])
            );
        }
        let c = Cluster(Arc::new(Inner {
            node: station.call.to_uppercase(),
            station: station.clone(),
            users: Mutex::new(Vec::new()),
            spots: Mutex::new(VecDeque::new()),
            next_id: AtomicU64::new(1),
            segments: Mutex::new(Vec::new()),
        }));
        let c2 = c.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let c = c2.clone();
                std::thread::spawn(move || {
                    let peer = stream.peer_addr().map(|a| a.to_string()).unwrap_or_default();
                    if let Err(e) = c.session(stream) {
                        eprintln!("cluster: {peer}: {e}");
                    }
                });
            }
        });
        Ok(c)
    }

    /// Set the frequency range currently decoded (Hz).
    pub fn set_segment(&self, lo_hz: f64, hi_hz: f64) {
        let mut s = self.0.segments.lock().unwrap();
        if s.len() != 1 || s[0] != (lo_hz, hi_hz) {
            *s = vec![(lo_hz, hi_hz)];
        }
    }

    /// Set every frequency range decoded (Hz), one per band.
    pub fn set_segments(&self, segs: Vec<(f64, f64)>) {
        *self.0.segments.lock().unwrap() = segs;
    }

    /// CW Skimmer's answer to SETT: validation level and skimmed segments.
    fn sett(&self) -> String {
        let segs = self.0.segments.lock().unwrap();
        let body: Vec<String> = segs.iter().map(|(lo, hi)| format!("{:.1}-{:.1}", lo / 1e3, hi / 1e3)).collect();
        format!("SETT: vlNormal {}", body.join(","))
    }

    /// Three greeting lines in the shape the RBN Aggregator reads (welcome,
    /// program and operator, location with a 6-character locator), then the
    /// callsign prompt.
    fn greeting(&self) -> String {
        let st = &self.0.station;
        let node = &self.0.node;
        let name = if st.name.trim().is_empty() { node.clone() } else { st.name.trim().to_string() };
        let grid = st.grid.trim().to_uppercase();
        let qth = st.qth.trim();
        let loc = match (qth.is_empty(), grid.is_empty()) {
            (false, false) => format!("in {qth} ({grid})\r\n"),
            (true, false) => format!("in {grid} ({grid})\r\n"),
            (false, true) => format!("in {qth}\r\n"),
            (true, true) => String::new(),
        };
        if st.rbn_compat {
            // The RBN Aggregator only accepts a second line that starts with a
            // known product name; with "CW Skimmer" it reads the version, the
            // callsign, the QTH and the locator from this single line:
            // "CW Skimmer v.<ver> is operated by <name>, <call> in <qth> (<grid>)"
            // (it cuts the name off before ", <call>", so the comma is required).
            // The version stays our own, so RBN can tell this program apart.
            let qth = if qth.is_empty() { grid.as_str() } else { qth };
            return format!(
                "Welcome to the {node} Telnet cluster port!\r\n\
                 CW Skimmer v.{VERSION} is operated by {name}, {node} in {qth} ({grid})\r\n\
                 Please enter your callsign:\r\n"
            );
        }
        format!(
            "Welcome to the {node} Telnet cluster port!\r\n\
             Linux CW Skimmer v.{VERSION} is operated by {name}, {node}\r\n\
             {loc}Please enter your callsign:\r\n"
        )
    }

    pub fn node_call(&self) -> &str {
        &self.0.node
    }

    pub fn user_count(&self) -> usize {
        self.0.users.lock().unwrap().len()
    }

    /// Newest first.
    pub fn recent_spots(&self, n: usize) -> Vec<ClusterSpot> {
        self.0.spots.lock().unwrap().iter().rev().take(n).cloned().collect()
    }

    /// Publish a spot found by the skimmer (spotter `NODE-#`, RBN convention).
    pub fn add_skimmer_spot(&self, s: &Spot) {
        let comment = format!(
            // CW Skimmer's telnet format: no mode column, "<snr> dB" right after
            // the call; the RBN Aggregator rejects lines with a mode field.
            "{:>2} dB  {:>2} WPM  {}",
            s.snr_db.round() as i32,
            s.wpm.round() as i32,
            if s.cq { "CQ" } else { "DE" }
        );
        self.add_spot(ClusterSpot {
            freq_khz: (s.freq_hz / 100.0).round() / 10.0,
            call: s.call.clone(),
            spotter: format!("{}-#", self.0.node),
            comment,
            unix_time: s.unix_time,
            skimmer: true,
        });
    }

    /// Store and broadcast a spot. Returns false for a duplicate.
    pub fn add_spot(&self, spot: ClusterSpot) -> bool {
        {
            let mut spots = self.0.spots.lock().unwrap();
            let dupe = spots.iter().rev().take_while(|s| spot.unix_time.saturating_sub(s.unix_time) < DUPE_SECONDS).any(|s| {
                s.call == spot.call && s.spotter == spot.spotter && (s.freq_khz - spot.freq_khz).abs() < 1.0
            });
            if dupe {
                return false;
            }
            spots.push_back(spot.clone());
            if spots.len() > MAX_SPOTS {
                spots.pop_front();
            }
        }
        let line = format!("{}\r\n", spot.line());
        self.broadcast(|u| u.filter.passes(&spot), &line);
        true
    }

    /// Send `text` to every user matching `pred`; drop users whose socket fails.
    fn broadcast(&self, pred: impl Fn(&User) -> bool, text: &str) {
        let mut users = self.0.users.lock().unwrap();
        users.retain_mut(|u| {
            if !pred(u) {
                return true;
            }
            let ok = u.out.write_all(text.as_bytes()).is_ok();
            if !ok {
                let _ = u.out.shutdown(Shutdown::Both);
            }
            ok
        });
    }

    fn send_to(&self, id: u64, text: &str) {
        self.broadcast(|u| u.id == id, text);
    }

    fn prompt(&self, call: &str) -> String {
        let now = now();
        format!("{call} de {} {} {}Z skimmer >\r\n", self.0.node, date(now), hhmm(now))
    }

    fn session(&self, stream: TcpStream) -> io::Result<()> {
        stream.set_nodelay(true)?;
        stream.set_write_timeout(Some(Duration::from_secs(3)))?;
        let mut out = stream.try_clone()?;
        let mut rd = LineReader::new(stream.try_clone()?);
        // Greeting in the shape of a skimmer telnet port, which the RBN
        // Aggregator parses; the prompt line ends with CR LF.
        write!(out, "{}", self.greeting())?;

        // Login
        let mut call = None;
        let mut attempt = 0;
        while attempt < 3 {
            let Some(line) = rd.read_line()? else { return Ok(()) };
            let c = line.trim().to_uppercase();
            if c.is_empty() {
                continue;
            }
            // The Aggregator may send commands (SKIMMER/SETT, PASSWORD …)
            // before its callsign: answer them without counting an attempt.
            if c.starts_with("SKIMMER/") || c == "SETT" || c.starts_with("PASSWORD") {
                let reply = if c.ends_with("SETT") { self.sett() } else { format!("Unknown command: \"{c}\"") };
                write!(out, "{reply}\r\nPlease enter your callsign:\r\n")?;
                continue;
            }
            attempt += 1;
            if valid_login(&c) {
                call = Some(c);
                break;
            }
            write!(out, "Sorry, '{c}' is not a valid callsign.\r\n")?;
            if attempt < 3 {
                write!(out, "Please enter your callsign:\r\n")?;
            } else {
                write!(out, "Too many failed attempts, goodbye.\r\n")?;
            }
        }
        let Some(call) = call else {
            let _ = stream.shutdown(Shutdown::Both);
            return Ok(());
        };

        let id = self.0.next_id.fetch_add(1, Ordering::Relaxed);
        {
            let mut users = self.0.users.lock().unwrap();
            users.push(User { id, call: call.clone(), out: stream.try_clone()?, filter: Filter::default(), since: now() });
        }
        eprintln!("cluster: {call} connected");
        let n = self.user_count();
        self.send_to(
            id,
            &format!(
                "Hello {call}, this is {node}.\r\nCluster: {n} user{s} connected, {k} spots stored. Type HELP for a list of commands.\r\n{p}",
                node = self.0.node,
                s = if n == 1 { "" } else { "s" },
                k = self.0.spots.lock().unwrap().len(),
                p = self.prompt(&call)
            ),
        );

        // The RBN Aggregator sends its password right after the callsign; a
        // first line that is not a command is taken to be that and ignored.
        let mut first = true;
        loop {
            let Some(line) = rd.read_line()? else { break };
            let line = line.trim();
            if line.is_empty() {
                self.send_to(id, &self.prompt(&call));
                continue;
            }
            let reply = self.command(id, &call, line);
            if std::mem::take(&mut first)
                && matches!(&reply, Reply::Text(t) if t.starts_with("Sorry, unknown command"))
            {
                continue;
            }
            match reply {
                Reply::Text(t) => {
                    let mut t = t;
                    if !t.is_empty() && !t.ends_with("\r\n") {
                        t.push_str("\r\n");
                    }
                    t.push_str(&self.prompt(&call));
                    self.send_to(id, &t);
                }
                Reply::Quit => {
                    self.send_to(id, &format!("73 {call}, thanks for using {}.\r\n", self.0.node));
                    break;
                }
            }
            if !self.0.users.lock().unwrap().iter().any(|u| u.id == id) {
                break; // socket failed while writing
            }
        }
        self.0.users.lock().unwrap().retain(|u| u.id != id);
        let _ = stream.shutdown(Shutdown::Both);
        eprintln!("cluster: {call} disconnected");
        Ok(())
    }

    fn with_filter<R>(&self, id: u64, f: impl FnOnce(&mut Filter) -> R) -> Option<R> {
        let mut users = self.0.users.lock().unwrap();
        users.iter_mut().find(|u| u.id == id).map(|u| f(&mut u.filter))
    }

    fn command(&self, id: u64, call: &str, line: &str) -> Reply {
        let toks: Vec<&str> = line.split_whitespace().collect();
        let (verb, obj) = match toks[0].split_once('/') {
            Some((v, o)) => (v.to_lowercase(), o.to_lowercase()),
            None => (toks[0].to_lowercase(), String::new()),
        };
        let args = &toks[1..];
        let is = |v: &str, full: &str, min: usize| v.len() >= min && full.starts_with(v);
        let rest = |n: usize| -> String {
            // text after the first n tokens, preserving spacing
            let mut s = line;
            for _ in 0..n {
                s = s.trim_start();
                s = s.find(char::is_whitespace).map(|i| &s[i..]).unwrap_or("");
            }
            s.trim().to_string()
        };

        // CW Skimmer commands used by the RBN Aggregator.
        if (verb == "skimmer" && obj == "sett") || (verb == "sett" && obj.is_empty()) {
            return Reply::Text(self.sett());
        }
        if obj.is_empty() {
            if verb == "dx" {
                return Reply::Text(self.cmd_dx(call, args, &rest));
            }
            if is(&verb, "announce", 2) {
                let msg = sanitize(&rest(1));
                if msg.is_empty() {
                    return Reply::Text("Usage: ANNOUNCE <message>".into());
                }
                let text = format!("To ALL de {call}: {msg}\r\n");
                self.broadcast(|u| u.filter.announce && u.id != id, &text);
                return Reply::Text(String::new());
            }
            if is(&verb, "talk", 1) {
                let (Some(to), msg) = (args.first(), sanitize(&rest(2))) else {
                    return Reply::Text("Usage: TALK <call> <message>".into());
                };
                if msg.is_empty() {
                    return Reply::Text("Usage: TALK <call> <message>".into());
                }
                let to = to.to_uppercase();
                let base = |c: &str| c.split('-').next().unwrap_or(c).to_string();
                let present = self.0.users.lock().unwrap().iter().any(|u| base(&u.call) == base(&to));
                if !present {
                    return Reply::Text(format!("{to} is not connected."));
                }
                self.broadcast(|u| base(&u.call) == base(&to), &format!("{to} de {call}: {msg}\r\n"));
                return Reply::Text(format!("Message sent to {to}."));
            }
            if is(&verb, "help", 1) || verb == "?" {
                return Reply::Text(HELP.replace('\n', "\r\n"));
            }
            if is(&verb, "bye", 1) || is(&verb, "quit", 1) || verb == "exit" || verb == "logout" {
                return Reply::Quit;
            }
        } else if is(&verb, "show", 2) {
            if is(&obj, "dx", 1) {
                return Reply::Text(self.cmd_show_dx(args));
            }
            if is(&obj, "users", 1) {
                let users = self.0.users.lock().unwrap();
                let list: Vec<String> = users.iter().map(|u| format!("{} ({}Z)", u.call, hhmm(u.since))).collect();
                return Reply::Text(format!("Users connected to {}: {}", self.0.node, list.join(", ")));
            }
            if is(&obj, "time", 1) || is(&obj, "date", 2) {
                let n = now();
                return Reply::Text(format!("{} {}Z UTC", date(n), hhmm(n)));
            }
            if is(&obj, "filter", 1) {
                return Reply::Text(self.with_filter(id, |f| f.describe()).unwrap_or_default());
            }
            if is(&obj, "version", 1) {
                return Reply::Text(format!("skimmer {VERSION} built-in DX cluster node"));
            }
        } else if is(&verb, "accept", 3) || is(&verb, "reject", 3) {
            if !is(&obj, "spots", 1) {
                return Reply::Text("Only spot filters are supported: ACCEPT/SPOTS or REJECT/SPOTS ON <band>".into());
            }
            let bands: Vec<&str> = args.iter().copied().filter(|a| !a.eq_ignore_ascii_case("on")).collect();
            if bands.is_empty() {
                return Reply::Text(format!("Usage: {}/SPOTS ON <band>[,<band>...]  Bands: {}", verb.to_uppercase(), band_names()));
            }
            return match parse_ranges(&bands) {
                Err(e) => Reply::Text(e),
                Ok(r) => {
                    let accept = verb.starts_with('a');
                    let d = self
                        .with_filter(id, |f| {
                            if accept {
                                f.accept = r;
                            } else {
                                f.reject = r;
                            }
                            f.describe()
                        })
                        .unwrap_or_default();
                    Reply::Text(format!("Filter set.\r\n{d}"))
                }
            };
        } else if is(&verb, "clear", 2) {
            if is(&obj, "spots", 1) {
                self.with_filter(id, |f| {
                    f.accept.clear();
                    f.reject.clear();
                });
                return Reply::Text("Spot filters cleared.".into());
            }
        } else if verb == "set" || verb == "unset" {
            let on = verb == "set";
            let (neg, name) = match obj.strip_prefix("no") {
                Some(n) if !n.is_empty() => (true, n.to_string()),
                _ => (false, obj.clone()),
            };
            let value = on != neg;
            let what = match name.as_str() {
                "skimmer" | "skim" => Some("skimmer spots"),
                "dx" => Some("dx spots"),
                "announce" | "ann" => Some("announcements"),
                _ => None,
            };
            if let Some(what) = what {
                self.with_filter(id, |f| match name.as_str() {
                    "dx" => f.dx = value,
                    "announce" | "ann" => f.announce = value,
                    _ => f.skimmer = value,
                });
                return Reply::Text(format!("{what}: {}", if value { "on" } else { "off" }));
            }
        }
        Reply::Text(format!("Sorry, unknown command '{}'. Type HELP for a list of commands.", toks[0]))
    }

    fn cmd_dx(&self, call: &str, args: &[&str], rest: &dyn Fn(usize) -> String) -> String {
        const USAGE: &str = "Usage: DX <freq kHz> <call> [comment]";
        if args.len() < 2 {
            return USAGE.into();
        }
        let parse_f = |t: &str| t.parse::<f64>().ok().filter(|f| f.is_finite() && *f > 0.0);
        let (freq, dx) = match (parse_f(args[0]), parse_f(args[1])) {
            (Some(f), None) => (f, args[1]),
            (None, Some(f)) => (f, args[0]),
            _ => return USAGE.into(),
        };
        let freq = if freq < 1000.0 { freq * 1000.0 } else { freq }; // MHz given
        if !(100.0..=500_000_000.0).contains(&freq) {
            return format!("Frequency {freq} kHz is out of range.");
        }
        let Some(dxcall) = as_callsign(&dx.to_uppercase()) else {
            return format!("Sorry, '{dx}' is not a valid callsign.");
        };
        let spot = ClusterSpot {
            freq_khz: (freq * 10.0).round() / 10.0,
            call: dxcall,
            spotter: call.to_string(),
            comment: truncate(&sanitize(&rest(3)), 30),
            unix_time: now(),
            skimmer: false,
        };
        let line = spot.line();
        if self.add_spot(spot) {
            eprintln!("cluster: {line}");
            String::new()
        } else {
            "Duplicate spot ignored.".into()
        }
    }

    fn cmd_show_dx(&self, args: &[&str]) -> String {
        let mut n = 10usize;
        let mut ranges = Vec::new();
        let mut pattern: Option<String> = None;
        let mut i = 0;
        while i < args.len() {
            let a = args[i];
            if let Ok(v) = a.parse::<usize>() {
                n = v.clamp(1, 100);
            } else if a.eq_ignore_ascii_case("on") {
                if let Some(b) = args.get(i + 1) {
                    match parse_ranges(&[b]) {
                        Ok(r) => ranges.extend(r),
                        Err(e) => return e,
                    }
                    i += 1;
                }
            } else if let Some(r) = parse_range(a) {
                ranges.push(r);
            } else {
                pattern = Some(a.to_uppercase());
            }
            i += 1;
        }
        let spots = self.0.spots.lock().unwrap();
        let lines: Vec<String> = spots
            .iter()
            .rev()
            .filter(|s| ranges.is_empty() || ranges.iter().any(|r| s.freq_khz >= r.lo && s.freq_khz <= r.hi))
            .filter(|s| pattern.as_ref().is_none_or(|p| glob(p, &s.call)))
            .take(n)
            .map(|s| s.history_line())
            .collect();
        if lines.is_empty() { "No spots found.".into() } else { lines.join("\r\n") }
    }
}

enum Reply {
    Text(String),
    Quit,
}

const HELP: &str = "Commands (abbreviations accepted, e.g. SH/D, ACC/SPOTS):
  DX <freq> <call> [comment]      post a spot (freq in kHz, or MHz if < 1000)
  SH/DX [n] [ON <band>] [call]    last n spots (default 10); call may use * (G*, *ABC)
  SH/USERS                        connected users
  SH/TIME                         current UTC date and time
  SH/FILTER                       your current filters
  ACCEPT/SPOTS ON <band>[,...]    only receive spots on these bands
  REJECT/SPOTS ON <band>[,...]    do not receive spots on these bands
  CLEAR/SPOTS                     remove band filters
  SET/NOSKIMMER, SET/SKIMMER      hide/show automatic skimmer spots
  SET/NODX, SET/DX                stop/start receiving spots
  SET/NOANNOUNCE, SET/ANNOUNCE    stop/start receiving announcements
  ANNOUNCE <message>              message to all users
  TALK <call> <message>           message to one user
  BYE                             disconnect
Bands: 160m 80m 60m 40m 30m 20m 17m 15m 12m 10m 6m 4m 2m 70cm hf vhf, or <lo>/<hi> in kHz";

/// Callsign at login: a valid amateur call, optionally with an -SSID.
fn valid_login(c: &str) -> bool {
    let base = match c.split_once('-') {
        Some((b, ssid)) if !ssid.is_empty() && ssid.len() <= 2 && ssid.chars().all(|x| x.is_ascii_digit()) => b,
        Some(_) => return false,
        None => c,
    };
    as_callsign(base).as_deref() == Some(base)
}

/// Case-insensitive glob with `*`; without `*` it is a prefix match.
fn glob(pattern: &str, s: &str) -> bool {
    if !pattern.contains('*') {
        return s.starts_with(pattern);
    }
    let parts: Vec<&str> = pattern.split('*').collect();
    let mut pos = 0;
    for (i, p) in parts.iter().enumerate() {
        if p.is_empty() {
            continue;
        }
        if i == 0 {
            if !s.starts_with(p) {
                return false;
            }
            pos = p.len();
        } else if i == parts.len() - 1 {
            return s.len() >= pos + p.len() && s.ends_with(p);
        } else {
            match s[pos..].find(p) {
                Some(k) => pos += k + p.len(),
                None => return false,
            }
        }
    }
    true
}

fn sanitize(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_graphic() || *c == ' ').collect()
}

fn truncate(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn hhmm(t: u64) -> String {
    format!("{:02}{:02}", (t / 3600) % 24, (t / 60) % 60)
}

/// Year, month and day of a Unix time.
pub fn civil(t: u64) -> (i64, i64, i64) {
    // Civil-from-days (H. Hinnant).
    let z = (t / 86400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}

/// `15-Dec-2026` from a Unix time.
fn date(t: u64) -> String {
    let (y, m, d) = civil(t);
    const MON: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    format!("{:02}-{}-{}", d, MON[(m - 1) as usize], y)
}

/// Reads text lines from a telnet connection, discarding option negotiation.
struct LineReader {
    s: TcpStream,
    buf: [u8; 1024],
    len: usize,
    pos: usize,
    line: Vec<u8>,
    last_cr: bool,
}

impl LineReader {
    fn new(s: TcpStream) -> Self {
        Self { s, buf: [0; 1024], len: 0, pos: 0, line: Vec::new(), last_cr: false }
    }

    fn byte(&mut self) -> io::Result<Option<u8>> {
        if self.pos == self.len {
            self.len = match self.s.read(&mut self.buf) {
                Ok(0) => return Ok(None),
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => return self.byte(),
                Err(e) if e.kind() == io::ErrorKind::ConnectionReset => return Ok(None),
                Err(e) => return Err(e),
            };
            self.pos = 0;
        }
        self.pos += 1;
        Ok(Some(self.buf[self.pos - 1]))
    }

    fn read_line(&mut self) -> io::Result<Option<String>> {
        loop {
            let Some(b) = self.byte()? else { return Ok(None) };
            match b {
                0xFF => {
                    // IAC: skip the command and its option, or a whole subnegotiation.
                    match self.byte()? {
                        Some(251..=254) => {
                            self.byte()?;
                        }
                        Some(250) => {
                            let mut prev = 0;
                            while let Some(x) = self.byte()? {
                                if prev == 0xFF && x == 240 {
                                    break;
                                }
                                prev = x;
                            }
                        }
                        _ => {}
                    }
                }
                b'\n' if self.last_cr => self.last_cr = false,
                b'\r' | b'\n' => {
                    self.last_cr = b == b'\r';
                    let l = String::from_utf8_lossy(&self.line).to_string();
                    self.line.clear();
                    return Ok(Some(l));
                }
                0x08 | 0x7F => {
                    self.last_cr = false;
                    self.line.pop();
                }
                0 => {}
                _ => {
                    self.last_cr = false;
                    if self.line.len() < 512 && (b.is_ascii_graphic() || b == b' ') {
                        self.line.push(b);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        assert_eq!(date(0), "01-Jan-1970");
        assert_eq!(date(1_797_356_400), "15-Dec-2026");
        assert_eq!(date(951_782_400), "29-Feb-2000");
    }

    #[test]
    fn globbing() {
        assert!(glob("SP", "SP5ABC"));
        assert!(glob("SP*", "SP5ABC"));
        assert!(glob("*ABC", "SP5ABC"));
        assert!(glob("S*5*C", "SP5ABC"));
        assert!(!glob("DL*", "SP5ABC"));
        assert!(!glob("*XYZ", "SP5ABC"));
    }

    #[test]
    fn rbn_greeting() {
        let st = Station {
            call: "sq5tk".into(),
            name: "Tomek".into(),
            qth: "Warszawa".into(),
            grid: "ko02mf".into(),
            rbn_compat: true,
        };
        let c = Cluster::start(0, &st).unwrap();
        let g = c.greeting();
        let line = g.lines().nth(1).unwrap();
        assert_eq!(
            line,
            format!("CW Skimmer v.{VERSION} is operated by Tomek, SQ5TK in Warszawa (KO02MF)")
        );
        // the way the Aggregator 6.7 reads it (lengths must not go negative)
        let tokens: Vec<&str> = line.split(' ').collect();
        assert_eq!(tokens[2], format!("v.{VERSION}"));
        let grid = tokens.last().unwrap().replace([')', '('], "");
        assert_eq!(grid, "KO02MF");
        let s18 = &line[line.find("operated by").unwrap() + 12..];
        let s19 = &s18[..s18.len() - (3 + grid.len())];
        let qth = &s19[s19.find(" in ").unwrap() + 4..];
        assert_eq!(qth, "Warszawa");
        let s20 = &s19[..s19.len() - (qth.len() + 4)];
        let call = s20.split(' ').next_back().unwrap();
        assert_eq!(call, "SQ5TK");
        assert_eq!(&s20[..s20.len().checked_sub(call.len() + 2).unwrap()], "Tomek");
        assert!(valid_grid("KO02mf") && !valid_grid("KO02") && !valid_grid("ZZ99AA"));
    }

    #[test]
    fn logins() {
        assert!(valid_login("SP5ABC"));
        assert!(valid_login("SP5ABC-2"));
        assert!(!valid_login("HELLO"));
        assert!(!valid_login("SP5ABC-"));
        assert!(!valid_login("SP5ABC-XYZ"));
    }

    #[test]
    fn filters() {
        let s = |f: f64, sk: bool| ClusterSpot {
            freq_khz: f,
            call: "W1AW".into(),
            spotter: "X".into(),
            comment: String::new(),
            unix_time: 0,
            skimmer: sk,
        };
        let mut f = Filter::default();
        assert!(f.passes(&s(7020.0, true)));
        f.accept = parse_ranges(&["40m,20m"]).unwrap();
        assert!(f.passes(&s(14025.0, false)));
        assert!(!f.passes(&s(3525.0, false)));
        f.skimmer = false;
        assert!(!f.passes(&s(7020.0, true)));
        f.accept.clear();
        f.reject = parse_ranges(&["7000/7040"]).unwrap();
        assert!(!f.passes(&s(7020.0, false)));
        assert!(f.passes(&s(7050.0, false)));
    }
}

/// 6-character Maidenhead locator, e.g. KO02MF
pub fn valid_grid(g: &str) -> bool {
    let b = g.as_bytes();
    b.len() == 6
        && b[..2].iter().all(|c| (b'A'..=b'R').contains(&c.to_ascii_uppercase()))
        && b[2..4].iter().all(u8::is_ascii_digit)
        && b[4..].iter().all(|c| (b'A'..=b'X').contains(&c.to_ascii_uppercase()))
}
