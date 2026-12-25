//! Hermes Lite 2 over Ethernet (openHPSDR protocol 1).
//!
//! The radio is found by a UDP broadcast to port 1024 (or addressed
//! directly), configured with command-and-control (C&C) frames and then
//! streams 24-bit I/Q from up to four receivers. The reader turns that stream into
//! 32-bit float I/Q (`SampleFormat::Cf32`), so the engine treats it like any
//! other byte source. MOX is never set and the TX drive level is kept at 0,
//! unless a `Transmitter` is given (`--tx-port`): see `transmit.rs`.

use crate::i18n::{t, tf, M};
use crate::transmit::{FRAME, Transmitter};
use anyhow::{Context, Result};
use std::io::{self, Read};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const PORT: u16 = 1024;
/// Sample rates the radio offers (C&C register 0, C1 bits 1:0).
pub const RATES: [f64; 4] = [48_000.0, 96_000.0, 192_000.0, 384_000.0];
const PACKET_LEN: usize = 1032;
/// Packets lost since start, all radios (shown by the web dashboard).
pub static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Receivers the HL2 gateware runs at once.
pub const MAX_RX: usize = 4;

/// I/Q samples per receiver in one 504-byte frame: each sample slot holds
/// 6 bytes for every receiver and 2 of microphone audio.
const fn samples_per_frame(nrx: usize) -> usize {
    504 / (6 * nrx + 2)
}

#[derive(Clone, Debug)]
pub struct Device {
    pub addr: Ipv4Addr,
    pub mac: [u8; 6],
    pub gateware: (u8, u8),
    pub board: u8,
    pub busy: bool,
}

impl Device {
    pub fn describe(&self) -> String {
        let mac: Vec<String> = self.mac.iter().map(|b| format!("{b:02x}")).collect();
        let name = if self.board == 6 { "Hermes Lite 2".to_string() } else { format!("HPSDR board {}", self.board) };
        format!("{name} {} (MAC {}, gateware {}.{})", self.addr, mac.join(":"), self.gateware.0, self.gateware.1)
    }

    fn parse(data: &[u8], addr: Ipv4Addr) -> Option<Device> {
        if data.len() < 11 || data[0] != 0xEF || data[1] != 0xFE || !matches!(data[2], 2 | 3) {
            return None;
        }
        let mut mac = [0u8; 6];
        mac.copy_from_slice(&data[3..9]);
        let minor = if data.len() > 21 { data[21] } else { 0 };
        Some(Device { addr, mac, gateware: (data[9], minor), board: data[10], busy: data[2] == 3 })
    }
}

/// Broadcast addresses of the IPv4 interfaces, plus 255.255.255.255.
fn broadcast_addrs() -> Vec<Ipv4Addr> {
    let mut out = vec![Ipv4Addr::BROADCAST];
    #[cfg(unix)]
    unsafe {
        let mut ifap: *mut libc::ifaddrs = std::ptr::null_mut();
        if libc::getifaddrs(&mut ifap) == 0 {
            let mut p = ifap;
            while !p.is_null() {
                let ifa = &*p;
                let up = ifa.ifa_flags & libc::IFF_BROADCAST as libc::c_uint != 0;
                if up && !ifa.ifa_addr.is_null() && (*ifa.ifa_addr).sa_family as i32 == libc::AF_INET {
                    #[cfg(any(target_os = "linux", target_os = "android"))]
                    let b = ifa.ifa_ifu;
                    #[cfg(not(any(target_os = "linux", target_os = "android")))]
                    let b = ifa.ifa_dstaddr;
                    if !b.is_null() {
                        let sin = &*(b as *const libc::sockaddr_in);
                        let a = Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr));
                        if !out.contains(&a) {
                            out.push(a);
                        }
                    }
                }
                p = ifa.ifa_next;
            }
            libc::freeifaddrs(ifap);
        }
    }
    out
}

/// Send discovery requests to `targets` and collect the answers for `wait`.
fn discover_at(targets: &[Ipv4Addr], wait: Duration) -> Result<Vec<Device>> {
    let sock = UdpSocket::bind("0.0.0.0:0")?;
    sock.set_broadcast(true)?;
    sock.set_read_timeout(Some(Duration::from_millis(100)))?;
    let mut req = [0u8; 63];
    req[..3].copy_from_slice(&[0xEF, 0xFE, 0x02]);
    for _ in 0..2 {
        for a in targets {
            let _ = sock.send_to(&req, SocketAddrV4::new(*a, PORT));
        }
    }
    let mut found: Vec<Device> = Vec::new();
    let mut buf = [0u8; 1500];
    let end = Instant::now() + wait;
    while Instant::now() < end {
        if let Ok((n, SocketAddr::V4(from))) = sock.recv_from(&mut buf)
            && let Some(d) = Device::parse(&buf[..n], *from.ip())
            && !found.iter().any(|f| f.addr == d.addr)
        {
            found.push(d);
        }
    }
    Ok(found)
}

/// All radios answering on the local networks.
pub fn discover() -> Result<Vec<Device>> {
    discover_at(&broadcast_addrs(), Duration::from_millis(800))
}

/// Settings for one receiving session.
#[derive(Clone, Debug)]
pub struct Hl2Config {
    /// "auto" (broadcast discovery) or the radio's IPv4 address.
    pub addr: String,
    /// LNA gain in dB, -12..=48.
    pub gain: i32,
    /// Drive the open-collector outputs for the N2ADR filter board.
    pub n2adr: bool,
}

/// Find the radio named by `addr` ("auto" = the first free one found).
fn find(addr: &str) -> Result<Device> {
    let devs = if addr.eq_ignore_ascii_case("auto") || addr.is_empty() {
        discover()?
    } else {
        let ip: Ipv4Addr = addr.trim().parse().with_context(|| tf(M::ErrHl2Addr, &[&addr]))?;
        discover_at(&[ip], Duration::from_millis(800))?
    };
    if devs.is_empty() {
        anyhow::bail!(t(M::ErrHl2NotFound));
    }
    match devs.iter().find(|d| !d.busy) {
        Some(d) => Ok(d.clone()),
        None => anyhow::bail!(tf(M::ErrHl2Busy, &[&devs[0].addr])),
    }
}

/// Open-collector outputs for the N2ADR filter board (as in Quisk):
/// bits 0..5 pick the low-pass filter, bit 6 switches in the 3 MHz high-pass.
pub fn n2adr_oc(freq_hz: f64) -> u8 {
    let mhz = freq_hz / 1e6;
    if mhz < 2.5 {
        0x01
    } else if mhz < 4.5 {
        0x42
    } else if mhz < 8.0 {
        0x44
    } else if mhz < 15.0 {
        0x48
    } else if mhz < 22.0 {
        0x50
    } else {
        0x60
    }
}

/// Receive stream from the radio, read as 32-bit float little-endian I/Q.
pub struct Hl2Reader {
    sock: UdpSocket,
    regs: Vec<[u8; 5]>,
    next_reg: usize,
    tx_seq: u32,
    rx_seq: Option<u32>,
    /// Host packets are sent at the radio's 48 kHz TX audio rate:
    /// one per `send_every` received packets.
    send_every: u32,
    received: u32,
    /// Received I/Q, one buffer per receiver (cf32 bytes).
    outs: Vec<Vec<u8>>,
    pos: usize,
    pub lost: u64,
    tx: Option<Arc<Transmitter>>,
}

impl Hl2Reader {
    fn host_packet(&mut self) -> [u8; PACKET_LEN] {
        let mut p = [0u8; PACKET_LEN];
        p[..4].copy_from_slice(&[0xEF, 0xFE, 0x01, 0x02]);
        p[4..8].copy_from_slice(&self.tx_seq.to_be_bytes());
        self.tx_seq = self.tx_seq.wrapping_add(1);
        for frame in [8, 520] {
            p[frame..frame + 3].copy_from_slice(&[0x7F, 0x7F, 0x7F]);
            let r = self.regs[self.next_reg % self.regs.len()];
            self.next_reg += 1;
            // Audio and TX I/Q stay zero unless something is sent.
            let tx = self.tx.as_ref().and_then(|t| t.frame(&mut p[frame + 8..frame + 8 + 8 * FRAME]));
            p[frame + 3..frame + 8].copy_from_slice(&tx.map_or(r, |t| t.patch(r)));
        }
        p
    }

    fn send_control(&mut self) -> io::Result<()> {
        let p = self.host_packet();
        self.sock.send(&p).map(|_| ())
    }

    fn command(&self, start: bool) -> io::Result<()> {
        let mut p = [0u8; 64];
        p[..4].copy_from_slice(&[0xEF, 0xFE, 0x04, start as u8]);
        self.sock.send(&p).map(|_| ())
    }

    /// Unpack one received packet into `outs` (cf32 bytes).
    fn unpack(&mut self, p: &[u8]) {
        let nrx = self.outs.len();
        let spf = samples_per_frame(nrx);
        let seq = u32::from_be_bytes([p[4], p[5], p[6], p[7]]);
        if let Some(prev) = self.rx_seq {
            let gap = seq.wrapping_sub(prev).wrapping_sub(1);
            if gap > 0 && gap < 1 << 20 {
                self.lost += gap as u64;
                LOST.fetch_add(gap as u64, std::sync::atomic::Ordering::Relaxed);
                // Fill lost packets with silence so the time line (and the
                // times of spots in a recording) does not slip.
                if gap <= 4096 {
                    for out in &mut self.outs {
                        out.resize(out.len() + gap as usize * 2 * spf * 8, 0);
                    }
                }
            }
        }
        self.rx_seq = Some(seq);
        for frame in [8, 520] {
            if p[frame..frame + 3] != [0x7F, 0x7F, 0x7F] {
                continue;
            }
            if let Some(t) = &self.tx {
                t.report(&p[frame + 3..frame + 8]);
            }
            let mut s = frame + 8;
            for _ in 0..spf {
                for out in &mut self.outs {
                    let i = i32::from_be_bytes([p[s], p[s + 1], p[s + 2], 0]) >> 8;
                    let q = i32::from_be_bytes([p[s + 3], p[s + 4], p[s + 5], 0]) >> 8;
                    // The radio's I/Q is the mirror image of the convention the
                    // other sources use (a carrier above the NCO comes out below
                    // it), so the conjugate is passed on.
                    out.extend_from_slice(&(i as f32 / 8_388_608.0).to_le_bytes());
                    out.extend_from_slice(&(-q as f32 / 8_388_608.0).to_le_bytes());
                    s += 6;
                }
                s += 2; // microphone
            }
        }
    }

    /// Receive at least `min_bytes` of I/Q per receiver (less if the stream
    /// pauses after some data), keeping the radio configured.
    fn fill(&mut self, min_bytes: usize) -> io::Result<()> {
        let mut pkt = [0u8; 1500];
        let deadline = Instant::now() + Duration::from_secs(3);
        while self.outs[0].len() < min_bytes {
            match self.sock.recv(&mut pkt) {
                Ok(n) if n == PACKET_LEN && pkt[..4] == [0xEF, 0xFE, 0x01, 0x06] => {
                    self.unpack(&pkt[..n]);
                    self.received += 1;
                    if self.received >= self.send_every {
                        self.received = 0;
                        self.send_control()?;
                    }
                }
                Ok(_) => {}
                Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                    if !self.outs[0].is_empty() {
                        break;
                    }
                    if Instant::now() > deadline {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, t(M::ErrHl2Timeout)));
                    }
                    // Keep the radio configured if it has not started yet.
                    self.send_control()?;
                    self.command(true)?;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// Bytes of I/Q per receiver gathered per read, to keep the overhead low.
const CHUNK: usize = 16 * 2 * 63 * 8;

impl Read for Hl2Reader {
    /// Receiver 1's I/Q.
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.outs[0].len() {
            for out in &mut self.outs {
                out.clear();
            }
            self.pos = 0;
            self.fill(CHUNK)?;
        }
        let out = &self.outs[0];
        let n = buf.len().min(out.len() - self.pos);
        buf[..n].copy_from_slice(&out[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// One receiver's I/Q when several run at once (see `open_multi`).
pub struct Hl2Stream {
    rx: std::sync::mpsc::Receiver<io::Result<Vec<u8>>>,
    buf: Vec<u8>,
    pos: usize,
}

impl Read for Hl2Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(Ok(b)) => {
                    self.buf = b;
                    self.pos = 0;
                }
                Ok(Err(e)) => return Err(e),
                Err(_) => return Ok(0),
            }
        }
        let n = buf.len().min(self.buf.len() - self.pos);
        buf[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

impl Drop for Hl2Reader {
    fn drop(&mut self) {
        if let Some(t) = &self.tx {
            t.stop(None);
            let _ = self.send_control();
        }
        let _ = self.command(false);
    }
}

/// Find the radio, configure receiver 1 on `freq_hz` at `rate` and start streaming.
pub fn open(cfg: &Hl2Config, rate: f64, freq_hz: f64) -> Result<(Hl2Reader, Device)> {
    connect(cfg, rate, &[freq_hz], None)
}

/// As `open`, with one receiver on each of `freqs` (at most `MAX_RX`). A
/// thread reads the radio and hands each receiver's I/Q to its stream;
/// dropping all the streams stops the radio.
pub fn open_multi(cfg: &Hl2Config, rate: f64, freqs: &[f64], tx: Option<Arc<Transmitter>>) -> Result<(Vec<Hl2Stream>, Device)> {
    let (mut r, dev) = connect(cfg, rate, freqs, tx)?;
    let mut txs = Vec::new();
    let mut streams = Vec::new();
    for _ in freqs {
        let (tx, rx) = std::sync::mpsc::sync_channel(64);
        txs.push(tx);
        streams.push(Hl2Stream { rx, buf: Vec::new(), pos: 0 });
    }
    std::thread::Builder::new().name("hl2".into()).spawn(move || {
        loop {
            if let Err(e) = r.fill(CHUNK) {
                for tx in &txs {
                    let _ = tx.send(Err(io::Error::new(e.kind(), e.to_string())));
                }
                return;
            }
            let mut alive = false;
            for (tx, out) in txs.iter().zip(&mut r.outs) {
                alive |= tx.send(Ok(std::mem::take(out))).is_ok();
            }
            if !alive {
                return; // all streams dropped: `r` stops the radio
            }
        }
    })?;
    Ok((streams, dev))
}

/// The C&C registers for receivers on `freqs`.
fn registers(cfg: &Hl2Config, rate_code: u8, freqs: &[f64]) -> Vec<[u8; 5]> {
    let nrx = freqs.len();
    // One low-pass filter for all receivers: the one the highest needs.
    let top = freqs.iter().copied().fold(0.0, f64::max);
    let oc = if cfg.n2adr { n2adr_oc(top) } else { 0 };
    let gain = (cfg.gain.clamp(-12, 48) + 12) as u8;
    let f1 = (freqs[0].round() as u32).to_be_bytes();
    let mut regs = vec![
        // 0x00: sample rate, open-collector outputs, number of receivers
        // (C4 bits 5:3, minus one), duplex.
        [0x00, rate_code, oc << 1, 0x00, 0x04 | ((nrx as u8 - 1) << 3)],
        // 0x01: TX frequency (receiver 1's, so nothing moves if duplex is ignored).
        [0x01 << 1, f1[0], f1[1], f1[2], f1[3]],
        // 0x0a: HL2 LNA gain (C4 bit 6 = HL2 gain format).
        [0x0a << 1, 0x00, 0x00, 0x00, 0x40 | gain],
        // 0x09: TX drive level 0, PA off.
        [0x09 << 1, 0x00, 0x00, 0x00, 0x00],
    ];
    // 0x02..0x05: receiver 1..4 frequencies.
    for (k, f) in freqs.iter().enumerate() {
        let f = (f.round() as u32).to_be_bytes();
        regs.insert(1 + k, [(0x02 + k as u8) << 1, f[0], f[1], f[2], f[3]]);
    }
    regs
}

fn connect(cfg: &Hl2Config, rate: f64, freqs: &[f64], tx: Option<Arc<Transmitter>>) -> Result<(Hl2Reader, Device)> {
    anyhow::ensure!((1..=MAX_RX).contains(&freqs.len()), "HL2: 1 to {MAX_RX} receivers");
    let rate_code = RATES
        .iter()
        .position(|r| (*r - rate).abs() < 1.0)
        .ok_or_else(|| anyhow::anyhow!(tf(M::ErrHl2Rate, &[&rate])))? as u8;
    let dev = find(&cfg.addr)?;
    let sock = UdpSocket::bind("0.0.0.0:0")?;
    sock.connect(SocketAddrV4::new(dev.addr, PORT))?;
    sock.set_read_timeout(Some(Duration::from_millis(100)))?;
    let _ = set_recv_buffer(&sock, 4 << 20);

    let mut regs = registers(cfg, rate_code, freqs);
    regs.extend(tx.iter().flat_map(|t| t.registers()));
    let mut r = Hl2Reader {
        sock,
        regs,
        next_reg: 0,
        tx_seq: 0,
        rx_seq: None,
        // Packets carry fewer samples per receiver when more run.
        send_every: (rate / 48_000.0 * 63.0 / samples_per_frame(freqs.len()) as f64).round().max(1.0) as u32,
        received: 0,
        outs: vec![Vec::new(); freqs.len()],
        pos: 0,
        lost: 0,
        tx,
    };
    for _ in 0..3 {
        r.send_control()?;
    }
    r.command(true)?;
    Ok((r, dev))
}

#[cfg(unix)]
fn set_recv_buffer(sock: &UdpSocket, size: i32) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let r = unsafe {
        libc::setsockopt(
            sock.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_RCVBUF,
            &size as *const i32 as *const libc::c_void,
            std::mem::size_of::<i32>() as libc::socklen_t,
        )
    };
    if r == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

#[cfg(not(unix))]
fn set_recv_buffer(_sock: &UdpSocket, _size: i32) -> io::Result<()> {
    Ok(())
}

/// Sample rate for a band of `span_hz`: `requested` if the radio offers it,
/// else the lowest rate that holds the whole span (the engine requires
/// rate >= span) and whose decimated output (rate / round(rate / span), as
/// the engine computes it) is at least about the span.
pub fn pick_rate(requested: f64, span_hz: f64) -> f64 {
    if RATES.iter().any(|r| (*r - requested).abs() < 1.0) {
        return requested;
    }
    let out = |r: f64| r / (r / span_hz).round().max(1.0);
    *RATES.iter().find(|r| **r >= span_hz && out(**r) >= span_hz * 0.95).unwrap_or(&RATES[3])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reader(nrx: usize) -> Hl2Reader {
        Hl2Reader {
            sock: UdpSocket::bind("127.0.0.1:0").unwrap(),
            regs: vec![[0; 5]],
            next_reg: 0,
            tx_seq: 0,
            rx_seq: None,
            send_every: 1,
            received: 0,
            outs: vec![Vec::new(); nrx],
            pos: 0,
            lost: 0,
            tx: None,
        }
    }

    fn packet() -> [u8; PACKET_LEN] {
        let mut p = [0u8; PACKET_LEN];
        p[..4].copy_from_slice(&[0xEF, 0xFE, 0x01, 0x06]);
        for frame in [8, 520] {
            p[frame..frame + 3].copy_from_slice(&[0x7F, 0x7F, 0x7F]);
        }
        p
    }

    fn iq(out: &[u8], k: usize) -> (f32, f32) {
        let f = |o: usize| f32::from_le_bytes(out[o..o + 4].try_into().unwrap());
        (f(8 * k), f(8 * k + 4))
    }

    #[test]
    fn unpacks_24bit_iq() {
        let spf = samples_per_frame(1);
        assert_eq!(spf, 63);
        let mut r = reader(1);
        let mut p = packet();
        // First sample: I = +half scale, Q = -1 LSB.
        p[16..19].copy_from_slice(&[0x40, 0x00, 0x00]);
        p[19..22].copy_from_slice(&[0xFF, 0xFF, 0xFF]);
        r.unpack(&p);
        assert_eq!(r.outs[0].len(), 2 * spf * 8);
        assert_eq!(iq(&r.outs[0], 0), (0.5, 1.0 / 8_388_608.0)); // conjugated
        p[4..8].copy_from_slice(&5u32.to_be_bytes());
        r.unpack(&p);
        assert_eq!(r.lost, 4);
        // 4 lost packets filled with silence, then this packet.
        assert_eq!(r.outs[0].len(), (1 + 4 + 1) * 2 * spf * 8);
    }

    /// Without a transmitter, or with one that is idle or rehearses, the
    /// packets are those of a receiver.
    #[test]
    fn transmits_only_when_told_to() {
        let cfg = Hl2Config { addr: String::new(), gain: 20, n2adr: true };
        let packets = |tx: Option<Arc<Transmitter>>| {
            let mut r = reader(1);
            (r.regs, r.tx) = (registers(&cfg, 0, &[7.02e6]), tx);
            (0..50).map(|_| r.host_packet()).collect::<Vec<_>>()
        };
        let plain = packets(None);
        for p in &plain {
            assert!(p[11] & 1 == 0 && p[523] & 1 == 0 && p[16..520].iter().chain(&p[528..]).all(|b| *b == 0));
            // Drive 0, power amplifier off.
            assert!([8, 520].iter().all(|f| p[f + 3] != 0x12 || p[f + 4..f + 8] == [0; 4]));
        }
        assert!(packets(Some(Transmitter::new(0))) == plain);
        assert!(packets(Some(Transmitter::new(15))) == plain);
    }

    #[test]
    fn unpacks_four_receivers() {
        let spf = samples_per_frame(4);
        assert_eq!(spf, 19);
        let mut r = reader(4);
        let mut p = packet();
        // Sample slot: RX1..RX4 I/Q (6 bytes each), 2 bytes microphone.
        for slot in 0..2 {
            for k in 0..4 {
                let o = 16 + slot * 26 + 6 * k;
                p[o] = (0x10 * (k + 1) + slot) as u8;
            }
        }
        r.unpack(&p);
        for k in 0..4 {
            assert_eq!(r.outs[k].len(), 2 * spf * 8);
            for slot in 0..2 {
                let want = ((0x10 * (k + 1) + slot) << 16) as f32 / 8_388_608.0;
                assert_eq!(iq(&r.outs[k], slot).0, want, "rx {k} slot {slot}");
            }
        }
    }

    #[test]
    fn registers_for_four_bands() {
        let cfg = Hl2Config { addr: String::new(), gain: 20, n2adr: true };
        let regs = registers(&cfg, 1, &[7.0e6, 14.0e6, 18.068e6, 21.0e6]);
        // Four receivers (C4 bits 5:3 = 3), duplex, 21 MHz low-pass for all.
        assert_eq!(regs[0], [0x00, 1, 0x50 << 1, 0x00, 0x04 | 3 << 3]);
        for (k, f) in [7_000_000u32, 14_000_000, 18_068_000, 21_000_000].iter().enumerate() {
            let b = f.to_be_bytes();
            assert_eq!(regs[1 + k], [(0x02 + k as u8) << 1, b[0], b[1], b[2], b[3]]);
        }
        assert_eq!(registers(&cfg, 0, &[7.0e6])[0][4], 0x04);
    }

    #[test]
    fn rates_and_filters() {
        assert_eq!(pick_rate(2_000_000.0, 50_000.0), 96_000.0);
        assert_eq!(pick_rate(384_000.0, 50_000.0), 384_000.0);
        assert_eq!(pick_rate(2_000_000.0, 60_000.0), 192_000.0);
        assert_eq!(pick_rate(2_000_000.0, 100_000.0), 192_000.0);
        assert_eq!(pick_rate(2_000_000.0, 200_000.0), 384_000.0);
        assert_eq!(n2adr_oc(7_020_000.0), 0x44);
        assert_eq!(n2adr_oc(1_830_000.0), 0x01);
    }
}
