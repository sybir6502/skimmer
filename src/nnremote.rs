//! Running the neural decoder on another computer.
//!
//! `skimmer nn-server --model M` computes; `skimmer decode --model M
//! --nn-remote HOST:PORT` sends it windows of input. The local worker threads
//! and the connection take jobs from the same queue, so without the server
//! (or when it falls silent) the decoder works as if this option were not
//! given. There is no authentication or encryption: keep both ends on the
//! loopback interface and join them with an SSH tunnel.
//!
//! Protocol, little-endian. Hello: `CWNR1`, u64 model id; answer one byte, 0
//! when the server runs the same model. Request: u32 id, u32 frames, then 6
//! signed bytes per frame (`SCALE` steps per noise amplitude). Reply: u32 id,
//! u32 output frames, then for each the class (u8) and its probability (u16).

use crate::neural::{self, Best, Job, Model};
use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender};
use std::collections::HashMap;
use std::io::{BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const HELLO: &[u8; 5] = b"CWNR1";
const SCALE: f32 = 8.0;
/// Jobs sent and not yet answered.
const MAX_WAITING: usize = 48;
/// A job unanswered for so long: the connection is given up. Well below the
/// 8 s after which the analyzer would wait for the job.
const STALL: Duration = Duration::from_secs(3);
const RETRY: Duration = Duration::from_secs(5);
/// Longest window a server accepts (the decoder sends about 2700 frames).
const MAX_FRAMES: usize = 16384;

fn encode(id: u32, win: &[[f32; 6]]) -> Vec<u8> {
    let mut b = Vec::with_capacity(8 + win.len() * 6);
    b.extend_from_slice(&id.to_le_bytes());
    b.extend_from_slice(&(win.len() as u32).to_le_bytes());
    b.extend(win.iter().flatten().map(|v| (v * SCALE).round().clamp(-127.0, 127.0) as i8 as u8));
    b
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn bad(what: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, what)
}

// ---------------------------------------------------------------- server

pub fn serve(listen: &str, m: Arc<Model>) -> Result<()> {
    let l = TcpListener::bind(listen).with_context(|| listen.to_string())?;
    eprintln!("Neural decoder server on {}", l.local_addr()?);
    accept(l, m);
    Ok(())
}

fn accept(l: TcpListener, m: Arc<Model>) {
    for s in l.incoming().flatten() {
        let m = m.clone();
        std::thread::spawn(move || {
            eprintln!("client connected");
            match client(s, m) {
                Ok(n) => eprintln!("client gone after {n} windows"),
                Err(e) => eprintln!("client gone: {e}"),
            }
        });
    }
}

fn client(mut s: TcpStream, m: Arc<Model>) -> std::io::Result<usize> {
    let _ = s.set_nodelay(true);
    s.set_write_timeout(Some(Duration::from_secs(5)))?;
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut hello = [0; 13];
    s.read_exact(&mut hello)?;
    if &hello[..5] != HELLO {
        return Err(bad("not a skimmer"));
    }
    let same = hello[5..] == m.id.to_le_bytes();
    s.write_all(&[u8::from(!same)])?;
    if !same {
        return Err(bad("it runs another model"));
    }
    s.set_read_timeout(None)?;
    let out = Arc::new(Mutex::new(s.try_clone()?));
    let waiting = Arc::new(AtomicUsize::new(0));
    let mut r = BufReader::new(s);
    let mut n = 0;
    loop {
        let id = match read_u32(&mut r) {
            Ok(id) => id,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(n),
            Err(e) => return Err(e),
        };
        let t = read_u32(&mut r)? as usize;
        if t == 0 || t > MAX_FRAMES || waiting.load(Ordering::Relaxed) > 4 * MAX_WAITING {
            return Err(bad("implausible request"));
        }
        let mut b = vec![0; t * 6];
        r.read_exact(&mut b)?;
        let win = b.as_chunks::<6>().0.iter().map(|f| f.map(|v| v as i8 as f32 / SCALE)).collect();
        waiting.fetch_add(1, Ordering::Relaxed);
        n += 1;
        let (out, waiting) = (out.clone(), waiting.clone());
        let done = Box::new(move |best: Best| {
            let mut b = Vec::with_capacity(8 + 3 * best.len());
            b.extend_from_slice(&id.to_le_bytes());
            b.extend_from_slice(&(best.len() as u32).to_le_bytes());
            for (c, p) in best {
                b.push(c);
                b.extend_from_slice(&((p * 65535.0).round() as u16).to_le_bytes());
            }
            let s = out.lock().unwrap();
            if (&*s).write_all(&b).is_err() {
                let _ = s.shutdown(Shutdown::Both);
            }
            waiting.fetch_sub(1, Ordering::Relaxed);
        });
        let _ = neural::queue().0.send(Job { m: m.clone(), win, done });
    }
}

// ---------------------------------------------------------------- client

/// Keep a connection to the server at `addr` and let it take jobs.
pub fn start(addr: String, m: Arc<Model>) {
    std::thread::Builder::new()
        .name("nn-remote".into())
        .spawn(move || {
            let (tx, rx) = neural::queue();
            let mut said = String::new();
            loop {
                let e = match connect(&addr, m.id) {
                    Ok(s) => {
                        eprintln!("Neural decoder: {addr} helps");
                        let e = session(s, m.vocab_len(), rx, tx);
                        said.clear();
                        e
                    }
                    Err(e) => e.to_string(),
                };
                // Once for each reason, not at every attempt.
                if e != said {
                    eprintln!("Neural decoder: only this computer ({addr}: {e})");
                    said = e;
                }
                std::thread::sleep(RETRY);
            }
        })
        .expect("spawn nn-remote");
}

fn connect(addr: &str, id: u64) -> std::io::Result<TcpStream> {
    let a = addr.to_socket_addrs()?.next().ok_or_else(|| bad("no such address"))?;
    let mut s = TcpStream::connect_timeout(&a, STALL)?;
    s.set_nodelay(true)?;
    s.set_write_timeout(Some(STALL))?;
    s.set_read_timeout(Some(STALL))?;
    s.write_all(&[&HELLO[..], &id.to_le_bytes()].concat())?;
    let mut a = [0];
    s.read_exact(&mut a)?;
    if a[0] != 0 {
        return Err(bad("the server runs another model"));
    }
    s.set_read_timeout(None)?;
    Ok(s)
}

type Waiting = Mutex<HashMap<u32, (Job, Instant)>>;

/// Send jobs from `rx` until the connection fails; the unanswered ones go
/// back to `tx`. Returns why it ended.
fn session(mut s: TcpStream, classes: usize, rx: &Receiver<Job>, tx: &Sender<Job>) -> String {
    let waiting = Arc::new(Waiting::default());
    let dead = Arc::new(AtomicBool::new(false));
    let reader = s.try_clone().map(|r| {
        let (waiting, dead) = (waiting.clone(), dead.clone());
        std::thread::spawn(move || {
            let e = replies(BufReader::new(r), classes, &waiting).err();
            dead.store(true, Ordering::Relaxed);
            e.map_or_else(String::new, |e| e.to_string())
        })
    });
    let Ok(reader) = reader else { return "cannot read".into() };
    let mut id = 0u32;
    let mut why = None;
    while !dead.load(Ordering::Relaxed) {
        let (n, oldest) = {
            let w = waiting.lock().unwrap();
            (w.len(), w.values().map(|j| j.1.elapsed()).max().unwrap_or_default())
        };
        if oldest > STALL {
            why = Some("no answer".to_string());
            break;
        }
        if n >= MAX_WAITING {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        }
        let job = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(j) => j,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        id = id.wrapping_add(1);
        let b = encode(id, &job.win);
        waiting.lock().unwrap().insert(id, (job, Instant::now()));
        if let Err(e) = s.write_all(&b) {
            why = Some(e.to_string());
            break;
        }
        neural::STEPS_REMOTE.fetch_add(1, Ordering::Relaxed);
    }
    let _ = s.shutdown(Shutdown::Both);
    let r = reader.join().unwrap_or_default();
    for (_, (job, _)) in waiting.lock().unwrap().drain() {
        let _ = tx.send(job);
    }
    why.unwrap_or(r)
}

fn replies(mut r: impl Read, classes: usize, waiting: &Waiting) -> std::io::Result<()> {
    loop {
        let id = read_u32(&mut r)?;
        let n = read_u32(&mut r)? as usize;
        if n > MAX_FRAMES {
            return Err(bad("implausible reply"));
        }
        let mut b = vec![0; n * 3];
        r.read_exact(&mut b)?;
        let best: Best = b.as_chunks::<3>().0.iter().map(|&[c, p, q]| (c, u16::from_le_bytes([p, q]) as f32 / 65535.0)).collect();
        if best.iter().any(|&(c, _)| c as usize > classes) {
            return Err(bad("implausible reply"));
        }
        let job = waiting.lock().unwrap().remove(&id);
        if let Some((job, _)) = job {
            if n != neural::out_len(job.win.len()) {
                waiting.lock().unwrap().insert(id, job_again(job));
                return Err(bad("reply of a wrong length"));
            }
            (job.done)(best);
        }
    }
}

fn job_again(job: Job) -> (Job, Instant) {
    (job, Instant::now())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossbeam_channel::{bounded, unbounded};

    fn window(k: usize) -> Vec<[f32; 6]> {
        // multiples of 1/8 survive the trip exactly
        (0..200 + k).map(|i| std::array::from_fn(|j| ((i * 7 + j * 13 + k) % 41) as f32 / 8.0 - 2.5)).collect()
    }

    fn job(m: &Arc<Model>, k: usize) -> (Job, Receiver<Best>) {
        let (a, b) = bounded(1);
        (Job { m: m.clone(), win: window(k), done: Box::new(move |x| drop(a.send(x))) }, b)
    }

    #[test]
    fn same_result_as_here() {
        let m = Arc::new(Model::toy());
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let ms = m.clone();
        std::thread::spawn(move || accept(l, ms));
        assert!(connect(&addr, m.id + 1).is_err());
        let s = connect(&addr, m.id).unwrap();
        let (tx, rx) = unbounded();
        let jobs: Vec<_> = (0..100).map(|k| { let (j, r) = job(&m, k); tx.send(j).unwrap(); r }).collect();
        let n = m.vocab_len();
        std::thread::spawn(move || session(s, n, &rx, &tx));
        for (k, r) in jobs.iter().enumerate() {
            let got = r.recv_timeout(Duration::from_secs(20)).unwrap();
            let want = m.best_path(&window(k));
            assert_eq!(got.len(), want.len());
            assert!(got.iter().zip(&want).all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-4));
        }
    }

    /// A server that takes jobs and falls silent, or closes: every job comes back.
    #[test]
    fn jobs_come_back() {
        for close in [false, true] {
            let m = Arc::new(Model::toy());
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = l.local_addr().unwrap().to_string();
            let h = std::thread::spawn(move || {
                let mut s = l.accept().unwrap().0;
                s.read_exact(&mut [0; 13]).unwrap();
                s.write_all(&[0]).unwrap();
                s.read_exact(&mut [0; 500]).unwrap();
                if !close {
                    std::thread::sleep(STALL * 2);
                }
            });
            let s = connect(&addr, m.id).unwrap();
            let (tx, rx) = unbounded();
            let keep: Vec<_> = (0..10).map(|k| { let (j, r) = job(&m, k); tx.send(j).unwrap(); r }).collect();
            let t = Instant::now();
            let why = session(s, m.vocab_len(), &rx, &tx);
            assert!(!why.is_empty() && t.elapsed() < STALL + Duration::from_secs(1), "{why}");
            assert_eq!(rx.len(), 10);
            for j in rx.try_iter() {
                (j.done)(j.m.best_path(&j.win));
            }
            assert!(keep.iter().all(|r| r.try_recv().is_ok()));
            h.join().unwrap();
        }
    }
}
